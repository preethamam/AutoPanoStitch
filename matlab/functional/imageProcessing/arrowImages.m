function [names, starts, sizes] = arrowImages(file)
    %ARROWIMAGES Names and positions of the images in an Arrow file.
    %
    % Syntax
    %   [names, starts, sizes] = arrowImages(file)
    %
    % Description
    %   The file (stream or file format) needs a column with the fields bytes and
    %   path, as the library datasets of Hugging Face saves images. Only the names and
    %   positions are read: the images can be many gigabytes on a network drive.
    %
    % Inputs
    %   file - Arrow file.
    %
    % Outputs
    %   names  - 1-by-N string array of the names as stored; "" if a row has none.
    %   starts - 1-by-N positions of the first byte in the file, from 0.
    %   sizes  - 1-by-N sizes in bytes; 0 if a row has no image.
    %
    % Notes
    %   - Compressed Arrow files are not supported.
    %   - The descriptions in the file have the format FlatBuffers. A table is given
    %     here by the bytes of its message and its position, counted from 0.
    %
    % See also: imageSource

    arguments
        file (1, 1) string
    end

    [id, message] = fopen(file, 'r', 'ieee-le');
    assert(id >= 0, 'AutoPanoStitch:arrowFile', 'Cannot open the Arrow file %s: %s', file, message);
    closeFile = onCleanup(@() fclose(id));

    try
        [names, starts, sizes] = readMessages(id);
    catch ME
        error('AutoPanoStitch:arrowFile', 'Cannot read the Arrow file %s: %s', file, ME.message);
    end

end

function [names, starts, sizes] = readMessages(id)
    %READMESSAGES Go through the messages of an Arrow file.
    %
    % Syntax
    %   [names, starts, sizes] = readMessages(id)
    %
    % Inputs
    %   id - Identifier of the open file.
    %
    % Outputs
    %   names, starts, sizes - See arrowImages.

    arguments
        id (1, 1) double
    end

    names = strings(1, 0); starts = zeros(1, 0); sizes = zeros(1, 0);
    fseek(id, 0, 'eof');
    total = ftell(id);
    at = 0; first = -1; widths = [0, 0];
    if total >= 8 && isequal(readBytes(id, 0, 6), uint8('ARROW1')), at = 8; end

    while at + 8 <= total
        head = readBytes(id, at, 8);
        assert(all(head(1:4) == 255), 'it is not in the Arrow format');
        count = double(typecast(head(5:8), 'int32'));
        if count == 0, break, end
        data = readBytes(id, at + 8, count);
        table = number(data, 0, 'uint32');
        body = at + 8 + count;

        switch fieldNumber(data, table, 1, 'uint8')
            case 1 % description of the columns
                [first, widths] = findImages(data, fieldTable(data, table, 2));
            case 3 % rows
                assert(first >= 0, 'it has no description of its columns');
                [newNames, newStarts, newSizes] = readBatch(id, data, fieldTable(data, table, 2), body, first, widths);
                names = [names, newNames]; %#ok<AGROW>
                starts = [starts, newStarts]; %#ok<AGROW>
                sizes = [sizes, newSizes]; %#ok<AGROW>
        end

        at = body + fieldNumber(data, table, 3, 'int64');
        assert(at >= body, 'a message has a negative size');
    end

    assert(first >= 0, 'it has no description of its columns');
end

function [first, widths] = findImages(data, schema)
    %FINDIMAGES Find the image column.
    %
    % Syntax
    %   [first, widths] = findImages(data, schema)
    %
    % Inputs
    %   data   - Bytes of the message.
    %   schema - Position of the table with the columns.
    %
    % Outputs
    %   first  - Number of buffers in front of those of the fields bytes and path.
    %   widths - Bytes per position in the fields bytes and path: 4 or 8.

    arguments
        data (1, :) uint8
        schema (1, 1) double
    end

    first = 0;

    for column = fieldTables(data, schema, 1)
        fields = fieldTables(data, column, 5);
        names = arrayfun(@(field) fieldText(data, field, 0), fields);
        types = arrayfun(@(field) fieldNumber(data, field, 2, 'uint8'), fields);
        widths = 4 * ismember(types, [4, 5]) + 8 * ismember(types, [19, 20]);
        isStruct = fieldNumber(data, column, 2, 'uint8') == 13 && fieldPlace(data, column, 4) < 0;

        if isStruct && isequal(names, ["bytes", "path"]) && all(widths > 0)
            first = first + 1;
            return
        end

        first = first + countBuffers(data, column);
    end

    error('it has no column with the fields bytes and path');
end

function count = countBuffers(data, column)
    %COUNTBUFFERS Number of buffers of a column, with those of its fields.
    %
    % Syntax
    %   count = countBuffers(data, column)
    %
    % Inputs
    %   data   - Bytes of the message.
    %   column - Position of the table of the column.
    %
    % Outputs
    %   count - Number of buffers.

    arguments
        data (1, :) uint8
        column (1, 1) double
    end

    count = 2;
    if fieldPlace(data, column, 4) >= 0, return, end % numbers of the values in a dictionary

    % Buffers of the types 1 to 21 in the definition of the format; -1: not supported
    buffers = [0 2 2 3 3 2 2 2 2 2 2 2 1 -1 2 1 2 2 3 3 2];
    kind = fieldNumber(data, column, 2, 'uint8');
    assert(kind >= 1 && kind <= numel(buffers) && buffers(kind) >= 0, ...
        'the column %s has an unknown type', fieldText(data, column, 0));
    count = buffers(kind);

    for field = fieldTables(data, column, 5)
        count = count + countBuffers(data, field);
    end

end

function [names, starts, sizes] = readBatch(id, data, batch, body, first, widths)
    %READBATCH Names and positions of the images in some rows.
    %
    % Syntax
    %   [names, starts, sizes] = readBatch(id, data, batch, body, first, widths)
    %
    % Inputs
    %   id     - Identifier of the open file.
    %   data   - Bytes of the message.
    %   batch  - Position of the table of the rows.
    %   body   - Position of the values in the file.
    %   first  - Number of buffers in front of those of the images.
    %   widths - Bytes per position in the fields bytes and path.
    %
    % Outputs
    %   names, starts, sizes - See arrowImages.

    arguments
        id (1, 1) double
        data (1, :) uint8
        batch (1, 1) double
        body (1, 1) double
        first (1, 1) double
        widths (1, 2) double
    end

    names = strings(1, 0); starts = zeros(1, 0); sizes = zeros(1, 0);
    assert(fieldPlace(data, batch, 3) < 0, 'compressed Arrow files are not supported');
    rows = fieldNumber(data, batch, 0, 'int64');
    if rows == 0, return, end

    % Per field: which rows have a value, the positions and the values
    [list, count] = fieldList(data, batch, 2);
    assert(count >= first + 6, 'a buffer is missing');
    buffer = @(k) [number(data, list + 16 * (first + k), 'int64'), number(data, list + 16 * (first + k) + 8, 'int64')];
    ends = cell(1, 2);

    for k = 1:2
        places = buffer(3 * k - 2); values = buffer(3 * k - 1);
        types = {'int32', 'int64'};
        raw = readBytes(id, body + places(1), (rows + 1) * widths(k));
        ends{k} = double(typecast(raw, types{widths(k) / 4}));
        assert(ends{k}(1) >= 0 && ends{k}(end) <= values(2) && all(diff(ends{k}) >= 0), ...
            'the positions of the images are damaged');
    end

    images = buffer(2); texts = buffer(5);
    starts = body + images(1) + ends{1}(1:end - 1);
    sizes = diff(ends{1});
    text = readBytes(id, body + texts(1), ends{2}(end));
    names = arrayfun(@(a, b) string(native2unicode(text(a + 1:b), 'UTF-8')), ends{2}(1:end - 1), ends{2}(2:end));
end

function bytes = readBytes(id, at, count)
    %READBYTES Read a part of a file.
    %
    % Syntax
    %   bytes = readBytes(id, at, count)
    %
    % Inputs
    %   id    - Identifier of the open file.
    %   at    - Position of the first byte, from 0.
    %   count - Number of bytes.
    %
    % Outputs
    %   bytes - 1-by-count uint8 array.

    arguments
        id (1, 1) double
        at (1, 1) double
        count (1, 1) double
    end

    fseek(id, 0, 'eof');
    assert(at >= 0 && count >= 0 && at + count <= ftell(id), 'the file is damaged or incomplete');
    fseek(id, at, 'bof');
    bytes = reshape(fread(id, count, '*uint8'), 1, []);
    assert(numel(bytes) == count, 'the file is incomplete');
end

function value = number(data, at, type)
    %NUMBER Read a number in a message.
    %
    % Syntax
    %   value = number(data, at, type)
    %
    % Inputs
    %   data - Bytes of the message.
    %   at   - Position, from 0.
    %   type - Class of the number, for example 'int32'.
    %
    % Outputs
    %   value - The number as double.

    arguments
        data (1, :) uint8
        at (1, 1) double
        type (1, :) char
    end

    width = str2double(regexp(type, '\d+', 'match', 'once')) / 8;
    assert(at >= 0 && at + width <= numel(data), 'a position in a description is wrong');
    value = double(typecast(data(at + 1:at + width), type));
end

function place = fieldPlace(data, table, field)
    %FIELDPLACE Position of a field of a table.
    %
    % Syntax
    %   place = fieldPlace(data, table, field)
    %
    % Inputs
    %   data  - Bytes of the message.
    %   table - Position of the table.
    %   field - Number of the field in the definition of the table, from 0.
    %
    % Outputs
    %   place - Position, -1 if the field is not stored and has its default value.

    arguments
        data (1, :) uint8
        table (1, 1) double
        field (1, 1) double
    end

    place = -1;
    fields = table - number(data, table, 'int32');
    entry = 4 + 2 * field;
    if entry >= number(data, fields, 'uint16'), return, end
    offset = number(data, fields + entry, 'uint16');
    if offset > 0, place = table + offset; end
end

function value = fieldNumber(data, table, field, type)
    %FIELDNUMBER Read a field with a number.
    %
    % Syntax
    %   value = fieldNumber(data, table, field, type)
    %
    % Inputs
    %   data, table, field - See fieldPlace.
    %   type               - Class of the number.
    %
    % Outputs
    %   value - The number, 0 if it is not stored.

    arguments
        data (1, :) uint8
        table (1, 1) double
        field (1, 1) double
        type (1, :) char
    end

    value = 0;
    place = fieldPlace(data, table, field);
    if place >= 0, value = number(data, place, type); end
end

function table = fieldTable(data, table, field)
    %FIELDTABLE Position of the table that a field refers to.
    %
    % Syntax
    %   table = fieldTable(data, table, field)
    %
    % Inputs
    %   data, table, field - See fieldPlace.
    %
    % Outputs
    %   table - Position of the other table.

    arguments
        data (1, :) uint8
        table (1, 1) double
        field (1, 1) double
    end

    place = fieldPlace(data, table, field);
    table = place + number(data, place, 'uint32');
end

function [start, count] = fieldList(data, table, field)
    %FIELDLIST Find a field with a list.
    %
    % Syntax
    %   [start, count] = fieldList(data, table, field)
    %
    % Inputs
    %   data, table, field - See fieldPlace.
    %
    % Outputs
    %   start - Position of the first element.
    %   count - Number of elements, 0 if the field is not stored.

    arguments
        data (1, :) uint8
        table (1, 1) double
        field (1, 1) double
    end

    start = 0; count = 0;
    place = fieldPlace(data, table, field);
    if place < 0, return, end
    start = place + number(data, place, 'uint32');
    count = number(data, start, 'uint32');
    start = start + 4;
    assert(start + count <= numel(data), 'a list in a description is too long');
end

function tables = fieldTables(data, table, field)
    %FIELDTABLES Positions of the tables in a list.
    %
    % Syntax
    %   tables = fieldTables(data, table, field)
    %
    % Inputs
    %   data, table, field - See fieldPlace.
    %
    % Outputs
    %   tables - 1-by-T positions.

    arguments
        data (1, :) uint8
        table (1, 1) double
        field (1, 1) double
    end

    [start, count] = fieldList(data, table, field);
    places = start + 4 * (0:count - 1);
    tables = arrayfun(@(at) at + number(data, at, 'uint32'), places);
end

function text = fieldText(data, table, field)
    %FIELDTEXT Read a field with a text.
    %
    % Syntax
    %   text = fieldText(data, table, field)
    %
    % Inputs
    %   data, table, field - See fieldPlace.
    %
    % Outputs
    %   text - String scalar, "" if it is not stored.

    arguments
        data (1, :) uint8
        table (1, 1) double
        field (1, 1) double
    end

    [start, count] = fieldList(data, table, field);
    text = string(native2unicode(data(start + 1:start + count), 'UTF-8'));
end

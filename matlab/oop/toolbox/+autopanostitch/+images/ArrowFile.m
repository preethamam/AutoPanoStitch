classdef ArrowFile
    %ARROWFILE An Arrow file (stream or file format) with a column of encoded images.
    %
    % Syntax
    %   file = autopanostitch.images.ArrowFile(path)
    %
    % Description
    %   The column has the fields bytes and path, as the library datasets of Hugging
    %   Face saves images. Creating the object reads only the names and positions: the
    %   images can be many gigabytes on a network drive. Compressed Arrow files are not
    %   supported.
    %
    % See also: autopanostitch.images.ArrowSource, autopanostitch.images.FlatTable

    properties (SetAccess = private)
        % Name of the file
        Path (1, 1) string = ""
        % 1-by-N names of the images as stored; "" if a row has none
        Names (1, :) string = strings(1, 0)
    end

    properties (Access = private)
        % 1-by-N positions of the first byte in the file, from 0
        Starts (1, :) double = zeros(1, 0)
        % 1-by-N sizes in bytes; 0 if a row has no image
        Sizes (1, :) double = zeros(1, 0)
    end

    methods
        function obj = ArrowFile(path)
            %ARROWFILE Read the names and positions of the images.
            %
            % Syntax
            %   obj = autopanostitch.images.ArrowFile(path)
            %
            % Inputs
            %   path - Arrow file.
            %
            % Outputs
            %   obj - ArrowFile object.

            arguments
                path (1, 1) string = ""
            end

            obj.Path = path;
            if path == "", return, end
            [id, closeFile] = obj.openFile(); %#ok<ASGLU>

            try
                obj = obj.readMessages(id);
            catch ME
                error('autopanostitch:ArrowFile:Damaged', 'Cannot read the Arrow file %s: %s', path, ME.message);
            end
        end

        function content = read(obj, row)
            %READ Read the content of an image file.
            %
            % Syntax
            %   content = obj.read(row)
            %
            % Inputs
            %   row - Number of the image.
            %
            % Outputs
            %   content - 1-by-B uint8 array.

            arguments
                obj (1, 1)
                row (1, 1) double {mustBeInteger, mustBePositive}
            end

            assert(obj.Sizes(row) > 0, 'autopanostitch:ArrowFile:NoData', ...
                'Row %d of %s has no image data.', row, obj.Path);
            [id, closeFile] = obj.openFile(); %#ok<ASGLU>
            content = obj.readBytes(id, obj.Starts(row), obj.Sizes(row));
        end
    end

    methods (Access = private)
        function [id, closeFile] = openFile(obj)
            %OPENFILE Open the file for reading.
            %
            % Syntax
            %   [id, closeFile] = obj.openFile()
            %
            % Outputs
            %   id        - Identifier of the file.
            %   closeFile - onCleanup object that closes it.

            arguments
                obj (1, 1)
            end

            [id, message] = fopen(obj.Path, 'r');
            assert(id >= 0, 'autopanostitch:ArrowFile:Open', 'Cannot open the Arrow file %s: %s', obj.Path, message);
            closeFile = onCleanup(@() fclose(id));
        end

        function obj = readMessages(obj, id)
            %READMESSAGES Go through the messages of the file.
            %
            % Syntax
            %   obj = obj.readMessages(id)
            %
            % Inputs
            %   id - Identifier of the open file.
            %
            % Outputs
            %   obj - The object with names and positions.

            arguments
                obj (1, 1)
                id (1, 1) double
            end

            fseek(id, 0, 'eof');
            total = ftell(id);
            at = 0; first = -1; widths = [0, 0];
            if total >= 8 && isequal(obj.readBytes(id, 0, 6), uint8('ARROW1')), at = 8; end

            while at + 8 <= total
                head = obj.readBytes(id, at, 8);
                assert(all(head(1:4) == 255), 'autopanostitch:ArrowFile:Format', 'it is not in the Arrow format');
                count = double(typecast(head(5:8), 'int32'));
                if count == 0, break, end
                message = autopanostitch.images.FlatTable(obj.readBytes(id, at + 8, count));
                body = at + 8 + count;

                switch message.number(1, 'uint8')
                    case 1 % description of the columns
                        [first, widths] = obj.findImages(message.table(2));
                    case 3 % rows
                        assert(first >= 0, 'autopanostitch:ArrowFile:Format', 'it has no description of its columns');
                        obj = obj.readBatch(id, message.table(2), body, first, widths);
                end

                at = body + message.number(3, 'int64');
                assert(at >= body, 'autopanostitch:ArrowFile:Format', 'a message has a negative size');
            end

            assert(first >= 0, 'autopanostitch:ArrowFile:Format', 'it has no description of its columns');
        end

        function obj = readBatch(obj, id, batch, body, first, widths)
            %READBATCH Add the names and positions of the images in some rows.
            %
            % Syntax
            %   obj = obj.readBatch(id, batch, body, first, widths)
            %
            % Inputs
            %   id     - Identifier of the open file.
            %   batch  - FlatTable object with the description of the rows.
            %   body   - Position of the values in the file.
            %   first  - Number of buffers in front of those of the images.
            %   widths - Bytes per position in the fields bytes and path.
            %
            % Outputs
            %   obj - The object with more names and positions.

            arguments
                obj (1, 1)
                id (1, 1) double
                batch (1, 1) autopanostitch.images.FlatTable
                body (1, 1) double
                first (1, 1) double
                widths (1, 2) double
            end

            assert(~batch.has(3), 'autopanostitch:ArrowFile:Compressed', 'compressed Arrow files are not supported');
            rows = batch.number(0, 'int64');
            if rows == 0, return, end

            % Per field: which rows have a value, the positions and the values
            buffers = batch.ranges(2);
            assert(height(buffers) >= first + 6, 'autopanostitch:ArrowFile:Format', 'a buffer is missing');
            buffers = buffers(first + (1:6), :);
            types = {'int32', 'int64'};
            ends = cell(1, 2);

            for k = 1:2
                raw = obj.readBytes(id, body + buffers(3 * k - 1, 1), (rows + 1) * widths(k));
                ends{k} = double(typecast(raw, types{widths(k) / 4}));
                assert(ends{k}(1) >= 0 && ends{k}(end) <= buffers(3 * k, 2) && all(diff(ends{k}) >= 0), ...
                    'autopanostitch:ArrowFile:Format', 'the positions of the images are damaged');
            end

            text = obj.readBytes(id, body + buffers(6, 1), ends{2}(end));
            names = arrayfun(@(a, b) string(native2unicode(text(a + 1:b), 'UTF-8')), ends{2}(1:end - 1), ends{2}(2:end));
            obj.Names = [obj.Names, names];
            obj.Starts = [obj.Starts, body + buffers(3, 1) + ends{1}(1:end - 1)];
            obj.Sizes = [obj.Sizes, diff(ends{1})];
        end
    end

    methods (Static, Access = private)
        function [first, widths] = findImages(schema)
            %FINDIMAGES Find the image column.
            %
            % Syntax
            %   [first, widths] = obj.findImages(schema)
            %
            % Inputs
            %   schema - FlatTable object with the description of the columns.
            %
            % Outputs
            %   first  - Number of buffers in front of those of the fields bytes and path.
            %   widths - Bytes per position in the fields bytes and path: 4 or 8.

            arguments
                schema (1, 1) autopanostitch.images.FlatTable
            end

            first = 0;

            for column = schema.tables(1)
                fields = column.tables(5);
                names = arrayfun(@(field) field.text(0), fields);
                types = arrayfun(@(field) field.number(2, 'uint8'), fields);
                widths = 4 * ismember(types, [4, 5]) + 8 * ismember(types, [19, 20]);
                isStruct = column.number(2, 'uint8') == 13 && ~column.has(4);

                if isStruct && isequal(names, ["bytes", "path"]) && all(widths > 0)
                    first = first + 1;
                    return
                end

                first = first + autopanostitch.images.ArrowFile.countBuffers(column);
            end

            error('autopanostitch:ArrowFile:NoImages', 'it has no column with the fields bytes and path');
        end

        function count = countBuffers(column)
            %COUNTBUFFERS Number of buffers of a column, with those of its fields.
            %
            % Syntax
            %   count = obj.countBuffers(column)
            %
            % Inputs
            %   column - FlatTable object with the description of the column.
            %
            % Outputs
            %   count - Number of buffers.

            arguments
                column (1, 1) autopanostitch.images.FlatTable
            end

            count = 2;
            if column.has(4), return, end % numbers of the values in a dictionary

            % Buffers of the types 1 to 21 in the definition of the format; -1: not supported
            buffers = [0 2 2 3 3 2 2 2 2 2 2 2 1 -1 2 1 2 2 3 3 2];
            kind = column.number(2, 'uint8');
            assert(kind >= 1 && kind <= numel(buffers) && buffers(kind) >= 0, 'autopanostitch:ArrowFile:Type', ...
                'the column %s has an unknown type', column.text(0));
            count = buffers(kind);

            for field = column.tables(5)
                count = count + autopanostitch.images.ArrowFile.countBuffers(field);
            end
        end

        function bytes = readBytes(id, at, count)
            %READBYTES Read a part of a file.
            %
            % Syntax
            %   bytes = obj.readBytes(id, at, count)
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
            assert(at >= 0 && count >= 0 && at + count <= ftell(id), 'autopanostitch:ArrowFile:Format', ...
                'the file is damaged or incomplete');
            fseek(id, at, 'bof');
            bytes = reshape(fread(id, count, '*uint8'), 1, []);
            assert(numel(bytes) == count, 'autopanostitch:ArrowFile:Format', 'the file is incomplete');
        end
    end
end

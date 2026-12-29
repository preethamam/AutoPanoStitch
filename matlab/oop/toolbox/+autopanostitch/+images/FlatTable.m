classdef FlatTable
    %FLATTABLE A table in the metadata of an Arrow file, which has the format FlatBuffers.
    %
    % Syntax
    %   table = autopanostitch.images.FlatTable(data)
    %   table = autopanostitch.images.FlatTable(data, at)
    %
    % Description
    %   Fields have the numbers of the definition of the table, from 0. Positions are
    %   counted from 0 as well.
    %
    % See also: autopanostitch.images.ArrowFile

    properties (Access = private)
        % 1-by-B bytes of the message
        Data (1, :) uint8 = zeros(1, 0, 'uint8')
        % Position of the table
        At (1, 1) double = 0
    end

    methods
        function obj = FlatTable(data, at)
            %FLATTABLE Create a table.
            %
            % Syntax
            %   obj = autopanostitch.images.FlatTable(data)
            %   obj = autopanostitch.images.FlatTable(data, at)
            %
            % Inputs
            %   data - Bytes of the message.
            %   at   - Position of the table (default: the outermost one).
            %
            % Outputs
            %   obj - FlatTable object.

            arguments
                data (1, :) uint8 = zeros(1, 0, 'uint8')
                at (1, 1) double = -1
            end

            obj.Data = data;
            if at < 0 && ~isempty(data), at = obj.numberAt(0, 'uint32'); end
            obj.At = at;
        end

        function tf = has(obj, field)
            %HAS Check whether a field is stored.
            %
            % Syntax
            %   tf = obj.has(field)
            %
            % Inputs
            %   field - Number of the field.
            %
            % Outputs
            %   tf - false: the field has its default value.

            arguments
                obj (1, 1)
                field (1, 1) double
            end

            tf = obj.place(field) >= 0;
        end

        function value = number(obj, field, type)
            %NUMBER Read a field with a number.
            %
            % Syntax
            %   value = obj.number(field, type)
            %
            % Inputs
            %   field - Number of the field.
            %   type  - Class of the number, for example 'int32'.
            %
            % Outputs
            %   value - The number as double, 0 if it is not stored.

            arguments
                obj (1, 1)
                field (1, 1) double
                type (1, :) char
            end

            value = 0;
            at = obj.place(field);
            if at >= 0, value = obj.numberAt(at, type); end
        end

        function table = table(obj, field)
            %TABLE Read a field with another table.
            %
            % Syntax
            %   table = obj.table(field)
            %
            % Inputs
            %   field - Number of the field.
            %
            % Outputs
            %   table - FlatTable object.

            arguments
                obj (1, 1)
                field (1, 1) double
            end

            at = obj.place(field);
            table = autopanostitch.images.FlatTable(obj.Data, at + obj.numberAt(at, 'uint32'));
        end

        function tables = tables(obj, field)
            %TABLES Read a field with a list of tables.
            %
            % Syntax
            %   tables = obj.tables(field)
            %
            % Inputs
            %   field - Number of the field.
            %
            % Outputs
            %   tables - 1-by-T FlatTable array.

            arguments
                obj (1, 1)
                field (1, 1) double
            end

            [start, count] = obj.list(field);
            tables = autopanostitch.images.FlatTable.empty(1, 0);

            for at = start + 4 * (0:count - 1)
                tables(end + 1) = autopanostitch.images.FlatTable(obj.Data, at + obj.numberAt(at, 'uint32')); %#ok<AGROW>
            end
        end

        function text = text(obj, field)
            %TEXT Read a field with a text.
            %
            % Syntax
            %   text = obj.text(field)
            %
            % Inputs
            %   field - Number of the field.
            %
            % Outputs
            %   text - String scalar, "" if it is not stored.

            arguments
                obj (1, 1)
                field (1, 1) double
            end

            [start, count] = obj.list(field);
            text = string(native2unicode(obj.Data(start + 1:start + count), 'UTF-8'));
        end

        function ranges = ranges(obj, field)
            %RANGES Read a field with a list of parts of the message body.
            %
            % Syntax
            %   ranges = obj.ranges(field)
            %
            % Inputs
            %   field - Number of the field.
            %
            % Outputs
            %   ranges - R-by-2 array [start size] in bytes.

            arguments
                obj (1, 1)
                field (1, 1) double
            end

            [start, count] = obj.list(field);
            ranges = zeros(count, 2);

            for k = 1:count
                at = start + 16 * (k - 1);
                ranges(k, :) = [obj.numberAt(at, 'int64'), obj.numberAt(at + 8, 'int64')];
            end
        end
    end

    methods (Access = private)
        function value = numberAt(obj, at, type)
            %NUMBERAT Read a number at a position.
            %
            % Syntax
            %   value = obj.numberAt(at, type)
            %
            % Inputs
            %   at   - Position, from 0.
            %   type - Class of the number.
            %
            % Outputs
            %   value - The number as double.

            arguments
                obj (1, 1)
                at (1, 1) double
                type (1, :) char
            end

            width = str2double(regexp(type, '\d+', 'match', 'once')) / 8;
            assert(at >= 0 && at + width <= numel(obj.Data), 'autopanostitch:FlatTable:Damaged', ...
                'a position in a description is wrong');
            value = double(typecast(obj.Data(at + 1:at + width), type));
        end

        function at = place(obj, field)
            %PLACE Position of a field.
            %
            % Syntax
            %   at = obj.place(field)
            %
            % Inputs
            %   field - Number of the field.
            %
            % Outputs
            %   at - Position, -1 if the field is not stored.

            arguments
                obj (1, 1)
                field (1, 1) double
            end

            at = -1;
            fields = obj.At - obj.numberAt(obj.At, 'int32');
            entry = 4 + 2 * field;
            if entry >= obj.numberAt(fields, 'uint16'), return, end
            offset = obj.numberAt(fields + entry, 'uint16');
            if offset > 0, at = obj.At + offset; end
        end

        function [start, count] = list(obj, field)
            %LIST Find a field with a list.
            %
            % Syntax
            %   [start, count] = obj.list(field)
            %
            % Inputs
            %   field - Number of the field.
            %
            % Outputs
            %   start - Position of the first element.
            %   count - Number of elements, 0 if the field is not stored.

            arguments
                obj (1, 1)
                field (1, 1) double
            end

            start = 0; count = 0;
            at = obj.place(field);
            if at < 0, return, end
            start = at + obj.numberAt(at, 'uint32');
            count = obj.numberAt(start, 'uint32');
            start = start + 4;
            assert(start + count <= numel(obj.Data), 'autopanostitch:FlatTable:Damaged', ...
                'a list in a description is too long');
        end
    end
end

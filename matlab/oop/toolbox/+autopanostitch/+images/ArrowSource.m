classdef ArrowSource < autopanostitch.images.ImageSource
    %ARROWSOURCE Arrow files with an image column; several files are the parts of one set.
    %
    % Syntax
    %   source = autopanostitch.images.ArrowSource(files)
    %
    % See also: autopanostitch.images.ImageSource, autopanostitch.images.ArrowFile

    properties (Access = private)
        % 1-by-F Arrow files
        Parts (1, :) autopanostitch.images.ArrowFile = autopanostitch.images.ArrowFile.empty(1, 0)
        % N-by-2 numbers of the part and the row of each image
        Rows (:, 2) double = zeros(0, 2)
    end

    methods
        function obj = ArrowSource(files)
            %ARROWSOURCE Read the names and positions of the images.
            %
            % Syntax
            %   obj = autopanostitch.images.ArrowSource(files)
            %
            % Inputs
            %   files - 1-by-F Arrow files in the order of their rows.
            %
            % Outputs
            %   obj - ArrowSource object.

            arguments
                files (1, :) string {mustBeFile, mustBeNonempty}
            end

            names = cell(1, numel(files)); rows = cell(numel(files), 1);

            for k = 1:numel(files)
                obj.Parts(k) = autopanostitch.images.ArrowFile(files(k));
                names{k} = obj.Parts(k).Names;
                count = numel(names{k});
                rows{k} = [repmat(k, count, 1), (1:count)'];
            end

            % Only the file name counts; a row without one gets its number
            names = regexprep([names{:}], '^.*[/\\]', '');
            unnamed = find(names == "");
            names(unnamed) = compose("%06d", unnamed);
            rows = vertcat(rows{:});
            order = obj.nameOrder(names);
            obj.Names = names(order);
            obj.Rows = rows(order, :);
            obj.Files = files(obj.Rows(:, 1));
        end

        function [file, removeFile] = localFile(obj, index)
            %LOCALFILE Copy an image to a temporary file.
            %
            % Syntax
            %   [file, removeFile] = obj.localFile(index)
            %
            % Inputs
            %   index - Number of the image.
            %
            % Outputs
            %   file       - File name.
            %   removeFile - onCleanup object that deletes the file.

            arguments
                obj (1, 1)
                index (1, 1) double {mustBeInteger, mustBePositive}
            end

            content = obj.Parts(obj.Rows(index, 1)).read(obj.Rows(index, 2));
            [file, removeFile] = obj.temporaryFile(obj.Names(index), content);
        end
    end
end

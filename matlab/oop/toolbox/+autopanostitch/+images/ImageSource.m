classdef (Abstract) ImageSource
    %IMAGESOURCE Where the images of a set come from: loose files, an HDF5 file or Arrow files.
    %
    % Syntax
    %   source = autopanostitch.images.ImageSource.open(folder)
    %
    % Description
    %   Containers hold the original image files byte for byte, so an image gives the
    %   same pixels wherever it is stored.
    %
    % See also: autopanostitch.images.FolderSource, autopanostitch.images.Hdf5Source,
    %   autopanostitch.images.ArrowSource, autopanostitch.images.ImageSet

    properties (SetAccess = protected)
        % 1-by-N file names, sorted without regard to case
        Names (1, :) string = strings(1, 0)
        % 1-by-N image file or container of each image
        Files (1, :) string = strings(1, 0)
    end

    methods (Abstract)
        % LOCALFILE File that imread can open for an image.
        %
        % Syntax
        %   [file, removeFile] = obj.localFile(index)
        %
        % Inputs
        %   index - Number of the image.
        %
        % Outputs
        %   file       - File name.
        %   removeFile - onCleanup object that deletes a temporary file; [] for a loose
        %                image. Keep it as long as the file is needed.
        [file, removeFile] = localFile(obj, index)
    end

    methods (Static)
        function source = open(folder)
            %OPEN Find the images of a folder.
            %
            % Syntax
            %   source = ImageSource.open(folder)
            %
            % Description
            %   Loose images come first, then an HDF5 file (.h5, .hdf5), then Arrow files
            %   (.arrow), also those in a subfolder named train. Only names and positions
            %   are read.
            %
            % Inputs
            %   folder - Folder of the image set.
            %
            % Outputs
            %   source - ImageSource object without images if the folder has none.

            arguments
                folder (1, 1) string {mustBeFolder}
            end

            formats = imformats;
            files = autopanostitch.images.ImageSource.listFiles(folder, "." + string([formats.ext]));
            source = autopanostitch.images.FolderSource(files);
            if ~isempty(files), return, end
            files = autopanostitch.images.ImageSource.listFiles(folder, [".h5", ".hdf5"]);

            if ~isempty(files)
                assert(isscalar(files), 'autopanostitch:ImageSource:Several', ...
                    'There are several HDF5 files in %s: only one is allowed.', folder);
                source = autopanostitch.images.Hdf5Source(files);
                return
            end

            for place = [folder, fullfile(folder, "train")]
                files = autopanostitch.images.ImageSource.listFiles(place, ".arrow");
                [~, names] = fileparts(files);
                files = files(~startsWith(names, "cache-")); % intermediate results of Hugging Face

                if ~isempty(files)
                    source = autopanostitch.images.ArrowSource(files);
                    return
                end
            end
        end

        function count = count(folder)
            %COUNT Number of images in a folder.
            %
            % Syntax
            %   count = ImageSource.count(folder)
            %
            % Inputs
            %   folder - Folder of an image set.
            %
            % Outputs
            %   count - Number of images; 0 if they cannot be read. The error is reported when
            %           the set is stitched.

            arguments
                folder (1, 1) string
            end

            try
                count = numel(autopanostitch.images.ImageSource.open(folder).Names);
            catch
                count = 0;
            end
        end
    end

    methods (Static, Access = protected)
        function order = nameOrder(names)
            %NAMEORDER Order of file names without regard to case, as Windows sorts them.
            %
            % Syntax
            %   order = obj.nameOrder(names)
            %
            % Inputs
            %   names - 1-by-N string array.
            %
            % Outputs
            %   order - N-by-1 positions of the sorted names.

            arguments
                names (1, :) string
            end

            [~, order] = sortrows([upper(names); names]');
        end

        function [file, removeFile] = temporaryFile(name, content)
            %TEMPORARYFILE Write an image of a container to a file, because imread needs one.
            %
            % Syntax
            %   [file, removeFile] = obj.temporaryFile(name, content)
            %
            % Inputs
            %   name    - Name of the image; its extension is kept.
            %   content - uint8 array with the bytes of the image file.
            %
            % Outputs
            %   file       - File name.
            %   removeFile - onCleanup object that deletes the file.

            arguments
                name (1, 1) string
                content (:, 1) uint8
            end

            [~, ~, extension] = fileparts(name);
            file = [tempname, char(extension)];
            removeFile = onCleanup(@() delete(file));
            id = fopen(file, 'w');
            assert(id >= 0, 'autopanostitch:ImageSource:Temporary', 'Cannot write the temporary file %s.', file);
            written = fwrite(id, content);
            fclose(id);
            assert(written == numel(content), 'autopanostitch:ImageSource:Temporary', ...
                'The disk of the temporary files is full: %s', file);
        end
    end

    methods (Static, Access = private)
        function files = listFiles(folder, extensions)
            %LISTFILES Files of a folder with some extensions, sorted by name.
            %
            % Syntax
            %   files = obj.listFiles(folder, extensions)
            %
            % Inputs
            %   folder     - Folder; it may be missing.
            %   extensions - String array of lower-case extensions with the point.
            %
            % Outputs
            %   files - 1-by-N string array of full names.

            arguments
                folder (1, 1) string
                extensions (1, :) string
            end

            files = strings(1, 0);
            if ~isfolder(folder), return, end
            found = dir(folder);
            found = found(~[found.isdir]);
            if isempty(found), return, end
            names = reshape(string({found.name}), 1, []);
            [~, ~, endings] = fileparts(names);
            names = names(ismember(lower(endings), extensions));
            if isempty(names), return, end
            files = fullfile(string(found(1).folder), names(autopanostitch.images.ImageSource.nameOrder(names)));
        end
    end
end

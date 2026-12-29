classdef FolderSource < autopanostitch.images.ImageSource
    %FOLDERSOURCE Loose image files in a folder.
    %
    % Syntax
    %   source = autopanostitch.images.FolderSource(files)
    %
    % See also: autopanostitch.images.ImageSource

    methods
        function obj = FolderSource(files)
            %FOLDERSOURCE Create the source.
            %
            % Syntax
            %   obj = autopanostitch.images.FolderSource(files)
            %
            % Inputs
            %   files - 1-by-N image files, sorted by name; can be empty.
            %
            % Outputs
            %   obj - FolderSource object.

            arguments
                files (1, :) string = strings(1, 0)
            end

            [~, names, extensions] = fileparts(files);
            obj.Names = names + extensions;
            obj.Files = files;
        end

        function [file, removeFile] = localFile(obj, index)
            %LOCALFILE File of an image, used where it is.
            %
            % Syntax
            %   [file, removeFile] = obj.localFile(index)
            %
            % Inputs
            %   index - Number of the image.
            %
            % Outputs
            %   file       - File name.
            %   removeFile - Always [].

            arguments
                obj (1, 1)
                index (1, 1) double {mustBeInteger, mustBePositive}
            end

            file = char(obj.Files(index));
            removeFile = [];
        end
    end
end

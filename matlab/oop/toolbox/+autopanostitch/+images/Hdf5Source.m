classdef Hdf5Source < autopanostitch.images.ImageSource
    %HDF5SOURCE An HDF5 file with whole image files.
    %
    % Syntax
    %   source = autopanostitch.images.Hdf5Source(file)
    %
    % Description
    %   The dataset data holds the content of all files one after another, offsets the
    %   start of each file and the end of the last one, and names the file names.
    %
    % See also: autopanostitch.images.ImageSource

    properties (Access = private)
        % 1-by-N positions of the first byte in data, from 0
        Starts (1, :) double = zeros(1, 0)
        % 1-by-N sizes in bytes
        Sizes (1, :) double = zeros(1, 0)
    end

    methods
        function obj = Hdf5Source(file)
            %HDF5SOURCE Read the names and positions of the images.
            %
            % Syntax
            %   obj = autopanostitch.images.Hdf5Source(file)
            %
            % Inputs
            %   file - HDF5 file.
            %
            % Outputs
            %   obj - Hdf5Source object.

            arguments
                file (1, 1) string {mustBeFile}
            end

            try
                offsets = reshape(double(h5read(file, '/offsets')), 1, []);
                names = reshape(string(h5read(file, '/names')), 1, []);
                total = prod(h5info(file, '/data').Dataspace.Size);
            catch ME
                error('autopanostitch:Hdf5Source:File', '%s needs the datasets data, offsets and names: %s', file, ME.message);
            end

            assert(numel(offsets) == numel(names) + 1 && all(diff([0, offsets, total]) >= 0), ...
                'autopanostitch:Hdf5Source:File', 'The offsets in %s do not fit to its data and names.', file);
            order = obj.nameOrder(names);
            sizes = diff(offsets);
            obj.Names = names(order);
            obj.Files = repmat(file, size(names));
            obj.Starts = offsets(order);
            obj.Sizes = sizes(order);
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

            assert(obj.Sizes(index) > 0, 'autopanostitch:Hdf5Source:NoData', ...
                'The image %s in %s has no data.', obj.Names(index), obj.Files(index));
            content = h5read(obj.Files(index), '/data', obj.Starts(index) + 1, obj.Sizes(index));
            [file, removeFile] = obj.temporaryFile(obj.Names(index), content);
        end
    end
end

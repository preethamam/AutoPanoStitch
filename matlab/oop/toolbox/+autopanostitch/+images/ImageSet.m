classdef ImageSet
    %IMAGESET Images of one folder with their features.
    %
    % Syntax
    %   imageSet = autopanostitch.images.ImageSet.load(folder, settings)
    %
    % Description
    %   Every worker reads an image, reduces it to the size limits and extracts its
    %   features in one go. Images are therefore sent between processes only once.
    %   16-bit images are reduced to 8 bits with one brightness range for the whole set.
    %   They are read twice: first to find the range.
    %
    % See also: autopanostitch.images.Image, autopanostitch.images.ImageSource,
    %   autopanostitch.images.ToneRange, autopanostitch.features.FeatureDetector

    properties
        % Name of the folder, used in the file names
        Name (1, 1) string = ""
        % 1-by-N images
        Images (1, :) autopanostitch.images.Image = autopanostitch.images.Image.empty(1, 0)
    end

    methods
        function obj = withoutDescriptors(obj)
            %WITHOUTDESCRIPTORS Release the descriptors, which only the matching needs.
            %
            % Syntax
            %   obj = obj.withoutDescriptors()
            %
            % Outputs
            %   obj - Image set whose images have no descriptors.

            arguments
                obj (1, 1)
            end

            [obj.Images.Descriptors] = deal([]);
        end
    end

    methods (Static)
        function obj = load(folder, settings)
            %LOAD Read the images of a folder and extract their features.
            %
            % Syntax
            %   obj = ImageSet.load(folder, settings)
            %
            % Inputs
            %   folder   - Folder with the images of one set, or with an HDF5 file or Arrow
            %              files that contain them.
            %   settings - Settings object; uses Images, Features and Panorama.FullSize.
            %
            % Outputs
            %   obj - ImageSet object.

            arguments
                folder (1, 1) string {mustBeFolder}
                settings (1, 1) autopanostitch.Settings = autopanostitch.Settings()
            end

            [~, name, extension] = fileparts(folder);
            obj = autopanostitch.images.ImageSet();
            obj.Name = name + extension; % a folder name can contain a dot
            source = autopanostitch.images.ImageSource.open(folder);
            numImages = numel(source.Names);
            assert(numImages > 0, 'autopanostitch:ImageSet:NoImages', 'There are no images in %s.', folder);
            detector = autopanostitch.features.FeatureDetector.create(settings.Features);
            limits = settings.Images;
            keepOriginal = settings.Panorama.FullSize;
            images = repmat(autopanostitch.images.Image(), 1, numImages);
            counts = zeros(65536, 1);

            parfor i = 1:numImages
                [images(i), imageCounts] = autopanostitch.images.ImageSet.loadImage(source, i, limits, detector, keepOriginal);
                counts = counts + imageCounts;
            end

            if any(counts) % 16-bit images: now their common range is known
                range = autopanostitch.images.ToneRange.ofCounts(counts);
                numbers = find(arrayfun(@(image) isempty(image.Pixels), images));
                deep = images(numbers);

                parfor k = 1:numel(numbers)
                    deep(k) = autopanostitch.images.ImageSet.loadImage(source, numbers(k), limits, detector, keepOriginal, range);
                end

                images(numbers) = deep;
            end

            obj.Images = images;
        end

        function image = resizeToLimits(image, maxHeight, maxWidth)
            %RESIZETOLIMITS Reduce an image that is larger than the size limits.
            %
            % Syntax
            %   image = obj.resizeToLimits(image, maxHeight, maxWidth)
            %
            % Description
            %   Both sides are scaled by one factor, so images of a set can end up with
            %   different sizes. They are not stretched to a common size: that would make
            %   the pixels non-square and break the rotation + focal length camera model
            %   (K = [f 0 cx; 0 f cy; 0 0 1]), which shows up as ghosting and smeared seams.
            %
            % Inputs
            %   image     - h-by-w or h-by-w-by-c image.
            %   maxHeight - Largest height in pixels, Inf for no limit.
            %   maxWidth  - Largest width in pixels, Inf for no limit.
            %
            % Outputs
            %   image - Reduced image; unchanged if it is within the limits.

            arguments
                image (:, :, :) {mustBeNumeric, mustBeNonempty}
                maxHeight (1, 1) double {mustBePositive}
                maxWidth (1, 1) double {mustBePositive}
            end

            scale = min(maxHeight / size(image, 1), maxWidth / size(image, 2));
            if scale < 1, image = imresize(image, scale, 'bicubic'); end
        end
    end

    methods (Static, Access = private)
        function [image, counts] = loadImage(source, index, limits, detector, keepOriginal, range)
            %LOADIMAGE Read one image, reduce it and extract its features.
            %
            % Syntax
            %   [image, counts] = ImageSet.loadImage(source, index, limits, detector, keepOriginal)
            %   image = ImageSet.loadImage(source, index, limits, detector, keepOriginal, range)
            %
            % Inputs
            %   source       - ImageSource object.
            %   index        - Number of the image.
            %   limits       - Settings group Images.
            %   detector     - FeatureDetector object.
            %   keepOriginal - true: keep the image at its original size as well.
            %   range        - ToneRange object for 16-bit images; empty: not known yet.
            %
            % Outputs
            %   image  - Image object; without pixels for a 16-bit image without range.
            %   counts - How often each value occurs in such an image, otherwise 0.

            arguments
                source (1, 1) autopanostitch.images.ImageSource
                index (1, 1) double
                limits (1, 1) autopanostitch.settings.Images
                detector (1, 1) autopanostitch.features.FeatureDetector
                keepOriginal (1, 1) logical
                range autopanostitch.images.ToneRange {mustBeScalarOrEmpty} = autopanostitch.images.ToneRange.empty
            end

            image = autopanostitch.images.Image();
            image.Name = source.Names(index);
            counts = 0;
            [file, removeFile] = source.localFile(index);

            try
                original = autopanostitch.images.ImageSet.readUpright(file, limits.AutoOrientation);
            catch ME
                if isempty(removeFile), rethrow(ME); end % the name of a temporary file does not help
                error('autopanostitch:ImageSet:Unreadable', 'Cannot read the image %s in %s: %s', ...
                    source.Names(index), source.Files(index), ME.message);
            end

            clear removeFile
            if ismember(size(original, 3), [2, 4]), original = original(:, :, 1:end - 1); end % transparency

            if isa(original, 'uint16')

                if isempty(range)
                    counts = autopanostitch.images.ToneRange.count(original);
                    return
                end

                original = range.reduce(original);
            end

            if size(original, 3) == 1, original = repmat(original, 1, 1, 3); end % grayscale
            image.Pixels = autopanostitch.images.ImageSet.resizeToLimits(original, limits.MaxHeight, limits.MaxWidth);
            image.Size = size(image.Pixels);
            [image.Descriptors, image.Keypoints] = detector.extract(image.Pixels);
            if keepOriginal, image.Original = original; end
        end

        function img = readUpright(filename, autoOrientation)
            %READUPRIGHT Read an image and turn it upright with its EXIF data.
            %
            % Syntax
            %   img = obj.readUpright(filename, autoOrientation)
            %
            % Inputs
            %   filename        - Image file.
            %   autoOrientation - true: apply the EXIF orientation | false: return the image as
            %                     stored.
            %
            % Outputs
            %   img - Image of the class stored in the file. It is returned as stored if the
            %         file has no orientation tag.

            arguments
                filename {mustBeTextScalar}
                autoOrientation (1, 1) logical
            end

            % Image reading with EXIF orientation handling
            img = imread(filename);

            if autoOrientation
                try
                    % Suppress all warnings during EXIF parsing
                    warnState = warning('off', 'all');
                    cleanupObj = onCleanup(@() warning(warnState));

                    info = imfinfo(filename);

                    if isfield(info, 'Orientation')

                        switch info.Orientation
                            case 1
                                % Normal - no rotation needed
                            case 2
                                img = flip(img, 2); % Horizontal flip
                            case 3
                                img = rot90(img, 2); % 180°
                            case 4
                                img = flip(img, 1); % Vertical flip
                            case 5
                                img = rot90(flip(img, 2), 1); % Transpose
                            case 6
                                img = rot90(img, -1); % 90° CW (common for portrait)
                            case 7
                                img = rot90(flip(img, 2), -1); % Transverse
                            case 8
                                img = rot90(img, 1); % 90° CCW
                        end

                    end

                catch
                    % No EXIF or couldn't read - keep as-is
                end
            else
                % If auto-orientation is disabled, do nothing
            end

        end
    end
end

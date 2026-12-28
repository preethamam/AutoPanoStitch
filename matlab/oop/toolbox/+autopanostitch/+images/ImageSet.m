classdef ImageSet
    %IMAGESET Images of one folder with their features.
    %
    % Syntax
    %   imageSet = autopanostitch.images.ImageSet.load(folder, settings)
    %
    % Description
    %   Every worker reads an image, reduces it to the size limits and extracts its
    %   features in one go. Images are therefore sent between processes only once.
    %
    % See also: autopanostitch.images.Image, autopanostitch.features.FeatureDetector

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
            %   folder   - Folder with the images of one set.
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
            files = imageDatastore(folder).Files;
            detector = autopanostitch.features.FeatureDetector.create(settings.Features);
            limits = settings.Images;
            keepOriginal = settings.Panorama.FullSize;
            images = repmat(autopanostitch.images.Image(), 1, numel(files));

            parfor i = 1:numel(files)
                images(i) = autopanostitch.images.ImageSet.loadImage(files{i}, limits, detector, keepOriginal);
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
        function image = loadImage(file, limits, detector, keepOriginal)
            %LOADIMAGE Read one image, reduce it and extract its features.
            %
            % Syntax
            %   image = ImageSet.loadImage(file, limits, detector, keepOriginal)
            %
            % Inputs
            %   file         - Image file.
            %   limits       - Settings group Images.
            %   detector     - FeatureDetector object.
            %   keepOriginal - true: keep the image at its original size as well.
            %
            % Outputs
            %   image - Image object.

            arguments
                file {mustBeTextScalar}
                limits (1, 1) autopanostitch.settings.Images
                detector (1, 1) autopanostitch.features.FeatureDetector
                keepOriginal (1, 1) logical
            end

            original = autopanostitch.images.ImageSet.readUpright(file, limits.AutoOrientation);
            if size(original, 3) == 1, original = repmat(original, 1, 1, 3); end % grayscale
            [~, name, extension] = fileparts(file);
            image = autopanostitch.images.Image();
            image.Name = [name, extension];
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

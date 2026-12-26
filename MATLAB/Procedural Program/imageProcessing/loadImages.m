function images = loadImages(input, folder)
    %LOADIMAGES Read an image set, reduce the images and extract their features.
    %
    % Syntax
    %   images = loadImages(input, folder)
    %
    % Description
    %   Every worker reads an image, reduces it to the size limits and extracts its
    %   features in one go. Images are therefore sent between processes only once,
    %   and the originals stay on the worker unless they are needed for rendering.
    %
    % Inputs
    %   input  - Settings struct (see inputs.m). Uses the groups images and features,
    %            and panorama.fullSize.
    %   folder - Folder with the images of one set.
    %
    % Outputs
    %   images - 1-by-N struct array with the fields
    %              name        - file name with extension
    %              image       - h-by-w-by-3 image, reduced to the size limits
    %              original    - image at its original size; [] unless
    %                            input.panorama.fullSize is true
    %              size        - [height width channels] of image
    %              keypoints   - K-by-2 keypoints [x y] in image
    %              descriptors - K-by-D matrix or binaryFeatures object.
    %
    % Notes
    %   - Each image is resized with one scale factor, so its aspect ratio is kept
    %     and the images can differ in size (see resizeImageToLimits).
    %
    % See also: getFeaturePoints, resizeImageToLimits, imageDatastore

    arguments
        input (1, 1) struct
        folder {mustBeTextScalar, mustBeFolder}
    end

    files = imageDatastore(folder).Files;
    images = repmat(struct('name', '', 'image', [], 'original', [], 'size', [], ...
        'keypoints', [], 'descriptors', []), 1, numel(files));

    parfor i = 1:numel(files)
        images(i) = loadImage(input, files{i});
    end

end

function item = loadImage(input, file)
    %LOADIMAGE Read one image, reduce it and extract its features.
    %
    % Syntax
    %   item = loadImage(input, file)
    %
    % Inputs
    %   input - Settings struct, see loadImages.
    %   file  - Image file.
    %
    % Outputs
    %   item - One element of the struct array that loadImages returns.

    arguments
        input (1, 1) struct
        file {mustBeTextScalar}
    end

    original = imreadAutoRotate(file, input.images.autoOrientation);
    if size(original, 3) == 1, original = repmat(original, 1, 1, 3); end % grayscale
    image = resizeImageToLimits(original, input.images.maxHeight, input.images.maxWidth);
    [descriptors, keypoints] = getFeaturePoints(input.features, image);

    [~, name, extension] = fileparts(file);
    if ~input.panorama.fullSize, original = []; end
    item = struct('name', [name extension], 'image', image, 'original', original, ...
        'size', size(image), 'keypoints', keypoints, 'descriptors', descriptors);
end

function img = imreadAutoRotate(filename, autoOrientation)
    %IMREADAUTOROTATE Read an image and turn it upright with its EXIF data.
    %
    % Syntax
    %   img = imreadAutoRotate(filename, autoOrientation)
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

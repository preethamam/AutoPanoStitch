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
    %   16-bit images are reduced to 8 bits with one brightness range for the whole
    %   set (see toneRange). They are read twice: first to find the range.
    %
    % Inputs
    %   input  - Settings struct (see inputs.m). Uses the groups images and features,
    %            and panorama.fullSize.
    %   folder - Folder with the images of one set, or with an HDF5 file or Arrow files
    %            that contain them (see imageSource).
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
    % See also: getFeaturePoints, resizeImageToLimits, imageSource

    arguments
        input (1, 1) struct
        folder {mustBeTextScalar, mustBeFolder}
    end

    source = imageSource(folder);
    numImages = numel(source.names);
    assert(numImages > 0, 'AutoPanoStitch:noImages', 'There are no images in %s.', folder);
    images = repmat(struct('name', '', 'image', [], 'original', [], 'size', [], ...
        'keypoints', [], 'descriptors', []), 1, numImages);
    counts = zeros(65536, 1);

    parfor i = 1:numImages
        [images(i), imageCounts] = loadImage(input, source, i, []);
        counts = counts + imageCounts;
    end

    if ~any(counts), return, end

    % 16-bit images: now their common range is known
    range = toneRange(counts);
    numbers = find(cellfun(@isempty, {images.image}));
    deep = images(numbers);

    parfor k = 1:numel(numbers)
        deep(k) = loadImage(input, source, numbers(k), range);
    end

    images(numbers) = deep;

end

function [item, counts] = loadImage(input, source, index, range)
    %LOADIMAGE Read one image, reduce it and extract its features.
    %
    % Syntax
    %   [item, counts] = loadImage(input, source, index, range)
    %
    % Inputs
    %   input  - Settings struct, see loadImages.
    %   source - Struct from imageSource.
    %   index  - Number of the image.
    %   range  - Brightness range for 16-bit images, [] if it is not known yet.
    %
    % Outputs
    %   item   - One element of the struct array that loadImages returns. Its field image
    %            stays empty for a 16-bit image without range.
    %   counts - How often each value occurs in a 16-bit image without range, otherwise 0.

    arguments
        input (1, 1) struct
        source (1, 1) struct
        index (1, 1) double
        range double
    end

    name = char(source.names(index));
    counts = 0;
    [file, removeFile] = localImageFile(source, index);

    try
        original = imreadAutoRotate(file, input.images.autoOrientation);
    catch ME
        if isempty(removeFile), rethrow(ME); end % the name of a temporary file does not help
        error('AutoPanoStitch:unreadableImage', 'Cannot read the image %s in %s: %s', name, source.files(index), ME.message);
    end

    clear removeFile
    if ismember(size(original, 3), [2, 4]), original = original(:, :, 1:end - 1); end % transparency

    if isa(original, 'uint16')

        if isempty(range)
            counts = accumarray(double(original(:)) + 1, 1, [65536, 1]);
            item = struct('name', name, 'image', [], 'original', [], 'size', [], 'keypoints', [], 'descriptors', []);
            return
        end

        original = reduceTones(original, range);
    end

    if size(original, 3) == 1, original = repmat(original, 1, 1, 3); end % grayscale
    image = resizeImageToLimits(original, input.images.maxHeight, input.images.maxWidth);
    [descriptors, keypoints] = getFeaturePoints(input.features, image);

    if ~input.panorama.fullSize, original = []; end
    item = struct('name', name, 'image', image, 'original', original, ...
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

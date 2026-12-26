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
    %              descriptors - K-by-D matrix or binaryFeatures object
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
    % LOADIMAGE Read one image, reduce it and extract its features.
    %   item = loadImage(input, file)
    %
    % Inputs
    %   input - settings struct, see loadImages
    %   file  - image file
    %
    % Outputs
    %   item - one element of the struct array that loadImages returns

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
    % IMREADAUTOROTATE Read an image file and correct its orientation using EXIF data.
    %
    %   IMG = IMREADAUTOROTATE(FILENAME, AUTOORIENTATION) reads the image at the path FILENAME,
    %   inspects available EXIF orientation metadata (if present), and returns
    %   IMG rotated and/or flipped so that it appears in the standard upright
    %   orientation. The image class (e.g., uint8, uint16) is kept.
    %
    %   Syntax
    %   ------
    %   img = imreadAutoRotate(filename, autoOrientation)
    %
    %   Inputs
    %   ------
    %   filename  - string or character vector specifying the path to the image
    %               file. Can be an absolute or relative path.
    %   autoOrientation - true
    %               applies the EXIF orientation, false returns the image
    %               as stored.
    %
    %   Outputs
    %   -------
    %   img       - image array as returned by imread (e.g., MxN for grayscale,
    %               MxNx3 for RGB) with orientation corrected.
    %
    %   Behavior / Notes
    %   ----------------
    %   - The function uses imread to load the image and imfinfo to query the
    %     EXIF metadata. If imfinfo fails or finds no orientation tag, the image
    %     is returned as stored.
    %   - EXIF orientation values and typical corrective actions:
    %       1: no change
    %       2: flip left-right (mirror horizontal)
    %       3: rotate 180 degrees
    %       4: flip up-down (mirror vertical)
    %       5: mirror horizontal, then rotate 90 degrees counterclockwise
    %       6: rotate 90 degrees clockwise
    %       7: mirror horizontal, then rotate 90 degrees clockwise
    %       8: rotate 90 degrees counterclockwise
    %   - Errors of imread, e.g., for a missing file, are not caught.
    %
    %   Examples
    %   --------
    %   img = imreadAutoRotate('photo.jpg', true);       % read and auto-rotate a JPEG
    %   img = imreadAutoRotate('C:\img\scan.tif', true);%  read a TIFF and correct orient
    %
    %   See also
    %   --------
    %   imread, imfinfo, rot90, flip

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

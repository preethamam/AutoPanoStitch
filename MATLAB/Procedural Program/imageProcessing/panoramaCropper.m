function croppedImage = panoramaCropper(input, stitchedImage)
    %PANORAMACROPPER Crop a stitched panorama to a rectangle without background.
    %
    % Syntax
    %   croppedImage = panoramaCropper(input, stitchedImage)
    %
    % Description
    %   Separates the images from the background by their brightness and returns the
    %   largest rectangle that lies completely inside the images. Holes in the images
    %   count as part of them.
    %
    % Inputs
    %   input         - Settings struct (see inputs.m). Uses panorama.canvasColor and
    %                   output.blackRange, whiteRange, imageOutlines and show.
    %   stitchedImage - M-by-N-by-3 image to crop, 8 bits per channel.
    %
    % Outputs
    %   croppedImage - Cropped image. An image with only background is returned
    %                  unchanged, with a warning.
    %
    % Notes
    %   - If output.imageOutlines and output.show are both true, the rectangle is drawn
    %     and exported to pano_bbox.jpg in the current folder.
    %
    % See also: savePanorama, imbinarize, imfill, exportgraphics

    arguments
        input (1, 1) struct
        stitchedImage (:, :, 3) {mustBeNumeric, mustBeNonempty}
    end

    canvasColor = validatestring(input.panorama.canvasColor, {'black', 'white'}, 'panoramaCropper', 'input.panorama.canvasColor');
    validateattributes([input.output.blackRange, input.output.whiteRange], {'numeric'}, ...
        {'numel', 2, '>=', 0, '<=', 255}, 'panoramaCropper', 'input.output.blackRange and whiteRange');

    % Initialize the variables
    w = size(stitchedImage, 2);
    h = size(stitchedImage, 1);

    % Convert the stitched image to grayscale and threshold it:
    % true inside the images, false in the background
    gray = rgb2gray(stitchedImage);

    if strcmp(canvasColor, 'black')
        BW = imbinarize(gray, double(input.output.blackRange) / 255);
    else
        BW = imbinarize(gray, double(input.output.whiteRange) / 255);
        BW = imcomplement(BW);
    end

    % Dark or bright spots inside the images are not background
    BW2 = imfill(BW, 'holes');

    % One column per image row, so that the loop below reads memory in order
    inside = double(BW2');

    % Largest rectangle of content that ends at each row
    maxarea = 0;
    height = zeros(1, w);
    left = zeros(1, w);
    right = zeros(1, w);

    ll = 0;
    rr = 0;
    hh = 0;
    nl = 0;

    for line = 1:h

        height = (height + 1) .* inside(:, line)'; % rows without background above each column

        for k = 1:w
            left(k) = k;

            while (left(k) > 1 && (height(k) <= height(left(k) - 1)))
                left(k) = left(left(k) - 1);
            end

        end

        for k = w:-1:1
            right(k) = k;

            while (right(k) < w && (height(k) <= height(right(k) + 1)))
                right(k) = right(right(k) + 1);
            end

        end

        for k = 1:w
            val = (right(k) - left(k) + 1) * height(k);

            if (maxarea < val)
                maxarea = val;
                ll = left(k);
                rr = right(k);
                hh = height(k);
                nl = line;
            end

        end

    end

    % Crop indexes: the rectangle fills rows nl-hh+1 to nl and columns ll to rr
    cropH = hh;
    cropW = rr - ll + 1;
    offsetx = ll;
    offsety = nl - hh + 1;

    % Cropped image
    if maxarea > 0
        croppedImage = stitchedImage(offsety:nl, ll:rr, :);
    else
        warning('Cannot crop the image. It has only background.');
        croppedImage = stitchedImage;
    end

    % Show the crop rectangle
    if (maxarea > 0 && input.output.imageOutlines && input.output.show)
        figure('Name', 'Crop rectangle panorama image');
        imshow(stitchedImage);
        hold on
        rectangle('Position', [offsetx offsety cropW cropH], 'EdgeColor', 'r', 'LineWidth', 2, 'LineStyle', '--')
        hold off

        ax = gcf;
        exportgraphics(ax, 'pano_bbox.jpg')
    end

end

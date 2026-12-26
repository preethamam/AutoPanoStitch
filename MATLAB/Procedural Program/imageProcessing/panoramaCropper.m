function croppedImage = panoramaCropper(input, stitchedImage)
    % PANORAMACROPPER Crop a stitched panorama to a rectangle without background.
    %   croppedImage = panoramaCropper(input, stitchedImage) separates the content
    %   from the background by thresholding with respect to the canvas color, and
    %   returns the largest rectangle that lies completely inside the content.
    %   Holes in the content count as content.
    %
    %   Inputs
    %   - input: settings struct (see inputs.m). Uses:
    %       panorama.canvasColor - "black" or "white" background for empty canvas.
    %       output.blackRange    - Threshold in [0,255] when canvasColor = "black".
    %       output.whiteRange    - Threshold in [0,255] when canvasColor = "white".
    %       output.imageOutlines - true: draw the crop rectangle ...
    %       output.show          - ... if panoramas are displayed.
    %   - stitchedImage: M-by-N-by-3 numeric RGB image to crop.
    %
    %   Output
    %   - croppedImage: Cropped RGB image. If the image has only background, it
    %     is returned unchanged and a warning is issued.
    %
    %   Notes
    %   - If output.imageOutlines and output.show are both true, the crop
    %     rectangle is drawn and exported to 'pano_bbox.jpg' in the
    %     current folder.
    %   - Assumes an 8-bit intensity range; thresholds are interpreted in [0,255].
    %
    %   See also savePanorama, imbinarize, imfill, exportgraphics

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

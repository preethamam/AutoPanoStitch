classdef PanoramaAnnotator
    %PANORAMAANNOTATOR Draws the outlines and numbers of the images on a panorama.
    %
    % Syntax
    %   annotator = autopanostitch.internal.PanoramaAnnotator()
    %   annotated = annotator.annotate(panorama, canvas, crop, showOutlines, showNumbers)

    methods
        function annotated = annotate(obj, panorama, canvas, crop, showOutlines, showNumbers)
            %ANNOTATE Draw the outline and/or the number of every image.
            %
            % Syntax
            %   annotated = obj.annotate(panorama, canvas, crop, showOutlines, showNumbers)
            %
            % Description
            %   Line width and font size follow the image size. Outlines that cross the cut
            %   of a full turn continue at the other end. Images that the projection does
            %   not show get no number. The colors are
            %   random, but the same in every run.
            %
            % Inputs
            %   panorama - Rendered panorama, uint8.
            %   canvas   - Canvas object.
            %   crop     - [firstRow lastRow firstCol lastCol] of panorama on the canvas.
            %   showOutlines - true: draw the image outlines (default true).
            %   showNumbers  - true: draw the image numbers (default true).
            %
            % Outputs
            %   annotated - Annotated copy of panorama.

            arguments
                obj (1, 1)
                panorama (:, :, 3) uint8
                canvas (1, 1) autopanostitch.Canvas
                crop (1, 4) double
                showOutlines (1, 1) logical = true
                showNumbers (1, 1) logical = true
            end

            N = size(canvas.ToImage, 3);
            [H, W, ~] = size(panorama);
            lines = cell(1, N);
            centers = zeros(N, 2);
            onCanvas = false(N, 1); % some projections leave images out

            for i = 1:N
                [x, y, centers(i, :)] = obj.imageOutline(canvas, i);
                x = x - crop(3) + 1; y = y - crop(1) + 1;
                centers(i, :) = centers(i, :) - crop([3 1]) + 1;
                points = obj.wrapTurn([x', y'; centers(i, :)], canvas);
                onCanvas(i) = any(all(points >= 1 & points <= [W, H], 2));
                if ~showOutlines, continue, end

                if canvas.Projection.IsTransposed
                    % A full turn runs down the canvas: swap x and y, and swap them back
                    lines{i} = cellfun(@flipud, obj.outlineOnCanvas(y, x, canvas.Period, H), 'UniformOutput', false);
                else
                    lines{i} = obj.outlineOnCanvas(x, y, canvas.Period, W);
                end

            end

            % Flat projections stretch the canvas far beyond the image size, so their
            % annotations follow the canvas size as well
            [lineWidth, fontSize] = obj.annotationSizes(canvas.ImageSizes, [H, W], canvas.Projection.IsStretched);
            colors = obj.brightColors(N);
            annotated = panorama;

            for i = 1:N

                for k = 1:numel(lines{i})
                    annotated = obj.drawLine(annotated, lines{i}{k}, colors(i, :), lineWidth);
                end

            end

            % Numbers at the projected image centers, kept on the canvas
            centers = obj.wrapTurn(centers, canvas);
            shown = onCanvas & all(isfinite(centers), 2);
            centers = max(1, min([W, H] - 2 * fontSize, centers));

            for i = find(shown & showNumbers)'
                annotated = obj.drawNumber(annotated, i, centers(i, :), fontSize);
            end

        end
    end

    methods (Static, Access = private)
        function image = drawLine(image, points, color, width)
            %DRAWLINE Draw a line with smooth edges.
            %
            % Syntax
            %   image = obj.drawLine(image, points, color, width)
            %
            % Description
            %   Computes only the pixels near the line, so the time does not depend on the
            %   size of the image as it does with insertShape.
            %
            % Inputs
            %   image  - H-by-W-by-3 uint8.
            %   points - 2-by-K corner points [x; y] in pixels, also outside the image.
            %   color  - 1-by-3 uint8.
            %   width  - Line width in pixels.
            %
            % Outputs
            %   image - Image with the line.

            arguments
                image (:, :, 3) uint8
                points (2, :) double
                color (1, 3) uint8
                width (1, 1) double {mustBePositive}
            end

            [H, W, ~] = size(image);
            reach = width / 2 + 0.5;                        % center of the line to the last pixel

            % Pieces that can touch the image, each at most half a line width long
            a = points(:, 1:end - 1); b = points(:, 2:end);
            near = all(max(a, b) >= 1 - reach & min(a, b) <= [W; H] + reach, 1);
            a = a(:, near); step = b(:, near) - a;
            count = max(1, ceil(vecnorm(step) / max(4, width / 2)));
            piece = repelem(1:numel(count), count);
            order = (1:numel(piece)) - repelem(cumsum(count) - count, count);
            step = step(:, piece) ./ count(piece);
            a = a(:, piece) + step .* (order - 1);

            % Pixels around each piece and their distance to it
            middle = round(a + step / 2);
            radius = ceil(reach + max(4, width / 2) / 2);
            [dx, dy] = meshgrid(-radius:radius);
            x = middle(1, :) + dx(:); y = middle(2, :) + dy(:);
            along = ((x - a(1, :)) .* step(1, :) + (y - a(2, :)) .* step(2, :)) ./ max(sum(step .^ 2, 1), eps);
            along = min(max(along, 0), 1);
            distance = hypot(x - a(1, :) - along .* step(1, :), y - a(2, :) - along .* step(2, :));
            cover = min(reach - distance, 1);               % 1 inside, below 1 at the edges
            drawn = cover > 0 & x >= 1 & x <= W & y >= 1 & y <= H;
            index = y(drawn) + (x(drawn) - 1) * H; cover = cover(drawn);

            % A pixel can belong to several pieces: the largest value is written last
            isEdge = cover < 1;
            inside = index(~isEdge);
            [cover, order] = sort(cover(isEdge)); index = index(isEdge); index = index(order);

            for channel = 1:3
                offset = (channel - 1) * H * W;
                old = double(image(index + offset));
                image(index + offset) = old + cover .* (double(color(channel)) - old);
                image(inside + offset) = color(channel);
            end

        end

        function image = drawNumber(image, number, position, fontSize)
            %DRAWNUMBER Write a number in a red box.
            %
            % Syntax
            %   image = obj.drawNumber(image, number, position, fontSize)
            %
            % Description
            %   Gives insertText only the part of the image with the box, which is much
            %   faster on large images.
            %
            % Inputs
            %   image    - H-by-W-by-3 uint8.
            %   number   - Number to write.
            %   position - [x y] of the upper left corner of the box.
            %   fontSize - Font size, up to 200.
            %
            % Outputs
            %   image - Image with the number.

            arguments
                image (:, :, 3) uint8
                number (1, 1) double
                position (1, 2) double
                fontSize (1, 1) double
            end

            label = num2str(number);
            first = floor(position);
            rows = first(2):min(size(image, 1), first(2) + 3 * fontSize);
            cols = first(1):min(size(image, 2), first(1) + (numel(label) + 2) * fontSize);
            image(rows, cols, :) = insertText(image(rows, cols, :), position - first + 1, label, ...
                'FontSize', fontSize, 'BoxColor', 'red', 'TextColor', 'white');
        end

        function points = wrapTurn(points, canvas)
            %WRAPTURN Move points into the first full turn of the canvas.
            %
            % Syntax
            %   points = obj.wrapTurn(points, canvas)
            %
            % Inputs
            %   points - N-by-2 [x y] in canvas pixels.
            %   canvas - Canvas object.
            %
            % Outputs
            %   points - The same points; unchanged if the canvas has no full turn.

            arguments
                points (:, 2) double
                canvas (1, 1) autopanostitch.Canvas
            end

            if isfinite(canvas.Period)
                k = 1 + canvas.Projection.IsTransposed; % direction of the full turn
                points(:, k) = mod(points(:, k) - 1, canvas.Period) + 1;
            end

        end

        function [x, y, center] = imageOutline(canvas, i)
            %IMAGEOUTLINE Project the border and the center of an image to the canvas.
            %
            % Syntax
            %   [x, y, center] = obj.imageOutline(canvas, i)
            %
            % Inputs
            %   canvas - Canvas object.
            %   i      - Image index.
            %
            % Outputs
            %   x, y   - Canvas columns and rows of the closed outline; NaN where the
            %            border is not visible.
            %   center - [x y] of the image center.

            arguments
                canvas (1, 1) autopanostitch.Canvas
                i (1, 1) double {mustBeInteger, mustBePositive}
            end

            h = canvas.ImageSizes(i, 1); w = canvas.ImageSizes(i, 2);
            n = max(256, ceil(max(h, w) / 4)); % points per edge
            inset = max(1, ceil(0.5 * max(h, w) / n)); % keeps the line inside the image
            u = linspace(1 + inset, w - inset, n); v = linspace(1 + inset, h - inset, n);
            one = ones(1, n);
            u = [u, (w - inset) * one, flip(u), (1 + inset) * one, (1 + w) / 2];
            v = [(1 + inset) * one, v, (h - inset) * one, flip(v), (1 + h) / 2];
            ray = canvas.ToImage(:, :, i) \ [u; v; ones(1, numel(u))];

            [x, y] = canvas.position(ray);
            center = [x(end), y(end)];
            x(end) = []; y(end) = [];
        end

        function lines = outlineOnCanvas(x, y, period, W)
            %OUTLINEONCANVAS Copies of a projected outline that are visible on the canvas.
            %
            % Syntax
            %   lines = obj.outlineOnCanvas(x, y, period, W)
            %
            % Description
            %   On a wrap-around canvas the outline is made continuous across the seam and
            %   repeated every full turn. Each copy that reaches the canvas is returned
            %   whole; drawLine cuts off the part outside the image, which leaves the
            %   box open at the seam instead of closing it with a false vertical edge.
            %
            % Inputs
            %   x, y   : 1-by-N outline coordinates in pixels. NaN breaks the line.
            %   period : width of a full turn in pixels, inf if the canvas does not wrap.
            %   W      : canvas width in pixels.
            %
            % Outputs
            %   lines  : 1-by-M cell array of 2-by-K points [x; y].

            arguments
                x (1, :) {mustBeNumeric, mustBeReal}
                y (1, :) {mustBeNumeric, mustBeReal}
                period (1, 1) {mustBeNumeric, mustBePositive}
                W (1, 1) {mustBeNumeric, mustBeFinite, mustBePositive}
            end

            lines = {};

            % Runs of finite points
            d = diff([false, isfinite(x) & isfinite(y), false]);
            runStart = find(d == 1); runEnd = find(d == -1) - 1;

            for r = 1:numel(runStart)
                if runEnd(r) == runStart(r), continue; end

                xr = x(runStart(r):runEnd(r));
                yr = y(runStart(r):runEnd(r));
                shifts = 0;

                if isfinite(period)
                    xr = unwrap(xr * (2 * pi / period)) * (period / (2 * pi));
                    shifts = (ceil((1 - max(xr)) / period):floor((W - min(xr)) / period)) * period;
                end

                for s = shifts
                    lines{end + 1} = [xr + s; yr]; %#ok<AGROW>
                end

            end

        end

        function colorMat = brightColors(N)
            %BRIGHTCOLORS Generate N vivid, bright RGB colors (uint8).
            %
            % Syntax
            %   colorMat = obj.brightColors(N)
            %
            % Description
            %   returns an N-by-3 uint8 matrix of saturated, high-intensity colors.
            %
            % Inputs
            %   N - Positive integer number of colors to generate.
            %
            % Outputs
            %   colorMat - N-by-3 uint8 matrix of RGB colors.

            arguments
                N (1, 1) {mustBeNumeric, mustBeFinite, mustBePositive}
            end

            % Random base colors, the same in every run
            lineRGB = rand(RandStream('twister', 'Seed', 0), N, 3);

            % Normalize each row so the maximum channel becomes 1
            maxChannel = max(lineRGB, [], 2);
            maxChannel(maxChannel == 0) = eps; % safety guard

            normalized = lineRGB ./ maxChannel;

            % Scale to RGB 0–255
            colorMat = uint8(255 * normalized);
        end

        function [lineWidth, fontSize] = annotationSizes(imageSizes, canvasSize, stretched)
            %ANNOTATIONSIZES Box line width and label font size for the image resolution.
            %
            % Syntax
            %   [lineWidth, fontSize] = obj.annotationSizes(imageSizes, canvasSize, stretched)
            %
            % Description
            %   A line width of 2 and a font size of 24 suit images with an 800 pixel long
            %   side. Both grow in proportion for larger images, so the annotations look
            %   the same with and without input resizing. They never go below 2 and 24.
            %
            % Inputs
            %   imageSizes - N-by-3 image sizes.
            %   canvasSize - [height width] of the panorama.
            %   stretched  - true: use the larger of the image and canvas scales, which
            %                keeps the annotations readable on strongly stretched canvases.
            %
            % Outputs
            %   lineWidth - Line width in pixels (integer, >= 2).
            %   fontSize  - Font size for insertText (integer, 24 to 200).

            arguments
                imageSizes (:, 3) double
                canvasSize (1, 2) double
                stretched (1, 1) logical
            end

            % Median, so that one odd-sized image does not set the scale
            scale = max(1, median(max(imageSizes(:, 1:2), [], 2)) / 800);
            if stretched, scale = max(scale, sqrt(prod(canvasSize)) / 1100); end
            lineWidth = round(2 * scale);
            fontSize = min(200, round(24 * scale)); % 200 is the limit of insertText
        end
    end
end

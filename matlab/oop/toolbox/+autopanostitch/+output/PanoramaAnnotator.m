classdef PanoramaAnnotator
    %PANORAMAANNOTATOR Draws the outlines and numbers of the images on a panorama.
    %
    % Syntax
    %   annotator = autopanostitch.output.PanoramaAnnotator()
    %   annotated = annotator.annotate(panorama, canvas, coverage, crop, showOutlines, showNumbers, useGPU)

    methods
        function annotated = annotate(obj, panorama, canvas, coverage, crop, showOutlines, showNumbers, useGPU)
            %ANNOTATE Draw the outline and/or the number of every image.
            %
            % Syntax
            %   annotated = obj.annotate(panorama, canvas, coverage, crop, showOutlines, showNumbers, useGPU)
            %
            % Description
            %   The outlines follow the border of the warped images pixel by pixel. Their
            %   width grows with the panorama and the images, the font size with the images.
            %   Images that the projection does not show get no number. The colors are
            %   random, but the same in every run.
            %
            % Inputs
            %   panorama - Rendered panorama, uint8.
            %   canvas   - Canvas object.
            %   coverage - Coverage object of the canvas.
            %   crop     - [firstRow lastRow firstCol lastCol] of panorama on the canvas.
            %   showOutlines - true: draw the image outlines (default true).
            %   showNumbers  - true: draw the image numbers (default true).
            %   useGPU       - true: compute the outlines on the GPU (default false). Use the
            %                  device that rendered the panorama: the other one can decide
            %                  differently about single border pixels.
            %
            % Outputs
            %   annotated - Annotated copy of panorama.

            arguments
                obj (1, 1)
                panorama (:, :, 3) uint8
                canvas (1, 1) autopanostitch.rendering.Canvas
                coverage (1, 1) autopanostitch.blending.Coverage
                crop (1, 4) double
                showOutlines (1, 1) logical = true
                showNumbers (1, 1) logical = true
                useGPU (1, 1) logical = false
            end

            N = size(canvas.ToImage, 3);
            [H, W, ~] = size(panorama);
            annotated = panorama;

            [lineWidth, fontSize] = obj.annotationSizes(canvas.ImageSizes, [H, W], canvas.Projection.IsStretched);

            if showOutlines
                colors = obj.brightColors(N);
                annotated = autopanostitch.utils.Gpu.tryOnGpu(@(useGPU) ...
                    obj.drawOutlines(panorama, canvas, coverage, crop, colors, lineWidth, useGPU), useGPU);
            end

            if ~showNumbers, return, end

            % Numbers at the projected image centers, kept on the canvas
            centers = zeros(N, 2);
            for i = 1:N, centers(i, :) = obj.imageCenter(canvas, i); end
            centers = obj.wrapTurn(centers - crop([3 1]) + 1, canvas);
            boxes = coverage.boxes(crop(1:2), crop(3:4)); % some projections leave images out
            shown = boxes(:, 1) > 0 & all(isfinite(centers), 2);
            centers = max(1, min([W, H] - 2 * fontSize, centers));

            for i = find(shown)'
                annotated = obj.drawNumber(annotated, i, centers(i, :), fontSize);
            end

        end
    end

    methods (Static, Access = private)
        function image = drawOutlines(image, canvas, coverage, crop, colors, width, useGPU)
            %DRAWOUTLINES Color the border pixels of every warped image.
            %
            % Syntax
            %   image = obj.drawOutlines(image, canvas, coverage, crop, colors, width, useGPU)
            %
            % Description
            %   A pixel belongs to the outline if it is inside the warped image and at most
            %   width pixels away from a pixel outside of it. The line therefore starts at
            %   the outermost pixels of the image and grows inwards only. The pixels inside
            %   are those that the renderer draws. An image that is cut at the end of a full
            %   turn or of the canvas has no border there. Works in tiles, which do not
            %   change the result.
            %
            % Inputs
            %   image    - Panorama, uint8.
            %   canvas   - Canvas object.
            %   coverage - Coverage object of the canvas.
            %   crop     - [firstRow lastRow firstCol lastCol] of image on the canvas.
            %   colors   - N-by-3 uint8, one color per image. Later images are on top.
            %   width    - Line width in pixels.
            %   useGPU   - true: compute on the GPU.
            %
            % Outputs
            %   image - Panorama with the outlines.

            arguments
                image (:, :, 3) uint8
                canvas (1, 1) autopanostitch.rendering.Canvas
                coverage (1, 1) autopanostitch.blending.Coverage
                crop (1, 4) double
                colors (:, 3) uint8
                width (1, 1) double {mustBeInteger, mustBePositive}
                useGPU (1, 1) logical
            end

            tileSize = 1024;

            for top = crop(1):tileSize:crop(2)

                for left = crop(3):tileSize:crop(4)
                    boxes = coverage.boxes([top, min(top + tileSize - 1, crop(2))], ...
                        [left, min(left + tileSize - 1, crop(4))]);

                    for i = find(boxes(:, 1) > 0)'
                        rows = boxes(i, 1):boxes(i, 2); cols = boxes(i, 3):boxes(i, 4);

                        % The pixels around the box tell where the image really ends
                        [~, weight] = canvas.warp([], i, cols(1) - width:cols(end) + width, ...
                            rows(1) - width:rows(end) + width, UseGPU = useGPU, Feather = false);
                        inside = gather(weight > 0);
                        if all(inside, 'all'), continue, end % no border here
                        border = inside & bwdist(~inside) <= width; % bwdist is not exact on the GPU
                        border = border(width + 1:end - width, width + 1:end - width);
                        if ~any(border, 'all'), continue, end

                        rows = rows - crop(1) + 1; cols = cols - crop(3) + 1;

                        for channel = 1:3
                            layer = image(rows, cols, channel);
                            layer(border) = colors(i, channel);
                            image(rows, cols, channel) = layer;
                        end

                    end

                end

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
                canvas (1, 1) autopanostitch.rendering.Canvas
            end

            if isfinite(canvas.Period)
                k = 1 + canvas.Projection.IsTransposed; % direction of the full turn
                points(:, k) = mod(points(:, k) - 1, canvas.Period) + 1;
            end

        end

        function center = imageCenter(canvas, i)
            %IMAGECENTER Project the center of an image to the canvas.
            %
            % Syntax
            %   center = obj.imageCenter(canvas, i)
            %
            % Inputs
            %   canvas - Canvas object.
            %   i      - Image index.
            %
            % Outputs
            %   center - Canvas position [x y], NaN if the projection does not show it.

            arguments
                canvas (1, 1) autopanostitch.rendering.Canvas
                i (1, 1) double {mustBeInteger, mustBePositive}
            end

            ray = canvas.ToImage(:, :, i) \ [(1 + canvas.ImageSizes(i, [2 1])') / 2; 1];
            [x, y] = canvas.position(ray);
            center = [x, y];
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
            %ANNOTATIONSIZES Outline width and label font size for the size of the panorama.
            %
            % Syntax
            %   [lineWidth, fontSize] = obj.annotationSizes(imageSizes, canvasSize, stretched)
            %
            % Description
            %   A line width of 2 and a font size of 24 suit images with an 800 pixel long
            %   side. Both grow in proportion for larger images, so the annotations look
            %   the same with and without input resizing. They never go below 2 and 24.
            %   The lines also grow with the panorama, so that they stay visible when a
            %   large one is shown as a whole.
            %
            % Inputs
            %   imageSizes - N-by-3 image sizes.
            %   canvasSize - [height width] of the panorama.
            %   stretched  - true: the font grows with the panorama as well, which keeps
            %                the numbers readable on strongly stretched canvases.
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
            lineScale = max(scale, sqrt(prod(canvasSize)) / 1100);
            if stretched, scale = lineScale; end
            lineWidth = round(2 * lineScale);
            fontSize = min(200, round(24 * scale)); % 200 is the limit of insertText
        end
    end
end

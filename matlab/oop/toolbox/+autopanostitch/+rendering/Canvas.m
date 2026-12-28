classdef Canvas
    %CANVAS Pixel grid of a panorama and its mapping to the input images.
    %
    % Syntax
    %   canvas = autopanostitch.rendering.Canvas(projection, Name=Value)
    %
    % Description
    %   Projections create the canvas. A pixel shows a position on their surface, a
    %   ray, and through ToImage a position in each image.
    %
    % Inputs
    %   projection - Projection object.
    %
    % Name-Value Arguments
    %   The other properties, see below.
    %
    % See also: autopanostitch.projections.Projection, autopanostitch.blending.Blender

    properties (SetAccess = immutable)
        Projection
        % [height width] in pixels
        Size (1, 2) double = [1 1]
        % Surface position of the first pixel
        Origin (1, 2) double = [0 0]
        % Pixels per surface unit [x y]
        Scale (1, 2) double = [1 1]
        % 3-by-3-by-N matrices from rays to positions in the images
        ToImage (3, 3, :) double = zeros(3, 3, 0)
        % N-by-3 image sizes
        ImageSizes (:, 3) double = zeros(0, 3)
        % Exponent of the view-angle weight
        AnglePower (1, 1) double = 0
        % Pixels of a full turn, Inf: no wrap-around
        Period (1, 1) double = Inf
        % Border pixels that don't shrink with the panorama
        EdgePad (1, 1) double = 0
    end

    methods
        function obj = Canvas(projection, values)
            arguments
                projection (1, 1) autopanostitch.projections.Projection = autopanostitch.projections.Planar()
                values.Size = [1 1]
                values.Origin = [0 0]
                values.Scale = [1 1]
                values.ToImage = zeros(3, 3, 0)
                values.ImageSizes = zeros(0, 3)
                values.AnglePower = 0
                values.Period = Inf
                values.EdgePad = 0
            end

            obj.Projection = projection;
            for name = string(fieldnames(values))', obj.(name) = values.(name); end
        end

        function [x, y] = position(obj, rays)
            %POSITION Pixel position of viewing rays.
            %
            % Syntax
            %   [x, y] = obj.position(rays)
            %
            % Inputs
            %   rays - 3-by-P rays in the coordinates of the canvas.
            %
            % Outputs
            %   x, y - 1-by-P positions in pixels, NaN where a ray is not shown.

            arguments
                obj (1, 1)
                rays (3, :) double
            end

            [a, b] = obj.Projection.toSurface(rays);
            if obj.Projection.IsTransposed, [a, b] = deal(b, a); end
            x = (a - obj.Origin(1)) * obj.Scale(1) + 1;
            y = (b - obj.Origin(2)) * obj.Scale(2) + 1;
        end

        function [rgb, weight] = warp(obj, image, i, x, y, options)
            %WARP Warp one image to a rectangular part of the panorama canvas.
            %
            % Syntax
            %   [rgb, weight] = obj.warp(image, i, x, y)
            %   [rgb, weight] = obj.warp(..., Name, Value)
            %
            % Description
            %   Projects every canvas pixel into the image and interpolates its color in
            %   one pass. On the GPU the pass is a single kernel (arrayfun), which needs no
            %   temporary arrays. The CPU runs the same formulas on whole matrices.
            %
            % Inputs
            %   image  - Source image, h-by-w-by-3 or h-by-w. It may be a reduced copy of
            %            image i. [] returns the weights only.
            %   i      - Image index in the canvas.
            %   x, y   - Canvas columns and rows (vectors, 1-based, fractions allowed).
            %
            % Name-Value Arguments
            %   'UseGPU'  - true: compute on the current GPU. Default: true if image is a
            %               gpuArray.
            %   'Feather' - true: weights fall from the image center to its edges
            %               (default) | false: view angle only.
            %   'Extend'  - true: repeat the edge colors outside the image | false: black
            %               (default).
            %
            % Outputs
            %   rgb    - numel(y)-by-numel(x)-by-3 single colors in [0,1].
            %   weight - numel(y)-by-numel(x) single weights: 0 outside the image, at
            %            least 1e-4 inside.

            arguments
                obj (1, 1)
                image (:, :, :) {mustBeNumeric}
                i (1, 1) double {mustBeInteger, mustBePositive}
                x (1, :) double
                y (1, :) double
                options.UseGPU (1, 1) logical = isgpuarray(image)
                options.Feather (1, 1) logical = true
                options.Extend (1, 1) logical = false
            end

            M = obj.ToImage(:, :, i);

            [M, origin] = obj.Projection.imageFrame(M, obj.Origin, obj.ImageSizes(i, :));

            [sx, cx, cy, sy, cz, visible] = obj.canvasRays(origin, x, y, options.UseGPU);
            M = single(M);
            [m11, m21, m31, m12, m22, m32, m13, m23, m33] = deal(M(1), M(2), M(3), M(4), M(5), M(6), M(7), M(8), M(9));
            h = single(obj.ImageSizes(i, 1)); w = single(obj.ImageSizes(i, 2));
            halfH = max(h - 1, 1) / 2; halfW = max(w - 1, 1) / 2;
            feather = options.Feather; extend = options.Extend;
            anglePower = single(obj.AnglePower);
            minDepth = single(1e-6); minWeight = single(1e-4);

            if options.UseGPU
                [sx, cx, cy, sy, cz] = deal(gpuArray(sx), gpuArray(cx), gpuArray(cy), gpuArray(sy), gpuArray(cz));
                if ~isempty(image), image = gpuArray(image); end
            end

            if isempty(image)
                rgb = [];

                if options.UseGPU
                    weight = arrayfun(@weightAt, sx, cx, cy, sy, cz);
                else
                    weight = weightAt(sx, cx, cy, sy, cz);
                end

                if ~isempty(visible), weight = weight .* visible; end
                return
            end

            if size(image, 3) == 1, image = repmat(image, 1, 1, 3); end

            % The image can be smaller than image i: scale the positions
            [hs, ws, ~] = size(image);
            scaleV = single(hs) / h; scaleU = single(ws) / w;
            lastRow = single(hs - 1); lastCol = single(ws - 1);
            toUnit = single(1);

            if isinteger(image)
                toUnit = 1 / single(intmax(underlyingType(image)));
            end

            if options.UseGPU
                [r, g, b, weight] = arrayfun(@colorAt, sx, cx, cy, sy, cz);
                rgb = cat(3, r, g, b);
            else
                [rgb, weight] = colorsOnCPU();
            end

            if ~isempty(visible), weight = weight .* visible; end

            function [u, v, weight] = project(sx, cx, cy, sy, cz)
                %PROJECT Image position and weight of canvas pixels.
                %
                % Syntax
                %   [u, v, weight] = project(sx, cx, cy, sy, cz)
                %
                % Description
                %   Works on scalars inside arrayfun and on matrices with implicit
                %   expansion.
                %
                % Inputs
                %   sx, cx, cy, sy, cz - Ray factors from canvasRays.
                %
                % Outputs
                %   u, v   - Image column and row.
                %   weight - Blending weight, 0 outside the image.

                X = sx .* cy; Z = cx .* cy + cz;
                depth = m31 .* X + m32 .* sy + m33 .* Z;
                inside = depth > minDepth;
                depth = max(depth, minDepth);
                u = (m11 .* X + m12 .* sy + m13 .* Z) ./ depth;
                v = (m21 .* X + m22 .* sy + m23 .* Z) ./ depth;
                inside = inside & u >= 1 & u <= w & v >= 1 & v <= h;
                weight = single(inside);

                if anglePower == 2 % much faster than a general power
                    weight = weight .* (depth .* depth ./ (X .* X + sy .* sy + Z .* Z));
                elseif anglePower > 0
                    weight = weight .* (depth ./ sqrt(X .* X + sy .* sy + Z .* Z)) .^ anglePower;
                end

                if feather
                    weight = weight .* (1 - abs(u - halfW - 1) ./ halfW) .* (1 - abs(v - halfH - 1) ./ halfH);
                end

                weight = max(weight, minWeight) .* single(inside);
            end

            function weight = weightAt(sx, cx, cy, sy, cz)
                %WEIGHTAT Weight of canvas pixels, without colors.
                %
                % Syntax
                %   weight = weightAt(sx, cx, cy, sy, cz)
                %
                % Inputs
                %   sx, cx, cy, sy, cz - Ray factors from canvasRays.
                %
                % Outputs
                %   weight - Blending weight, 0 outside the image.
                [~, ~, weight] = project(sx, cx, cy, sy, cz);
            end

            function [r, g, b, weight] = colorAt(sx, cx, cy, sy, cz)
                %COLORAT Color and weight of one canvas pixel (GPU kernel).
                %
                % Syntax
                %   [r, g, b, weight] = colorAt(sx, cx, cy, sy, cz)
                %
                % Description
                %   Keep the image reads in this form: arrayfun is about 5 times slower
                %   when the channel is a variable or the reads are moved to another
                %   function.
                %
                % Inputs
                %   sx, cx, cy, sy, cz - Ray factors from canvasRays (scalars).
                %
                % Outputs
                %   r, g, b - Bilinear color in [0,1].
                %   weight  - Blending weight, 0 outside the image.

                [u, v, weight] = project(sx, cx, cy, sy, cz);
                r = single(0); g = r; b = r;

                if weight > 0 || extend
                    u = min(max((u - 0.5) * scaleU + 0.5, 1), lastCol + 1);
                    v = min(max((v - 0.5) * scaleV + 0.5, 1), lastRow + 1);
                    col = max(min(floor(u), lastCol), 1); row = max(min(floor(v), lastRow), 1);
                    u = u - col; v = v - row;
                    w00 = (1 - u) * (1 - v) * toUnit; w10 = (1 - u) * v * toUnit;
                    w01 = u * (1 - v) * toUnit; w11 = u * v * toUnit;
                    r = w00 * single(image(row, col, 1)) + w10 * single(image(row + 1, col, 1)) + ...
                        w01 * single(image(row, col + 1, 1)) + w11 * single(image(row + 1, col + 1, 1));
                    g = w00 * single(image(row, col, 2)) + w10 * single(image(row + 1, col, 2)) + ...
                        w01 * single(image(row, col + 1, 2)) + w11 * single(image(row + 1, col + 1, 2));
                    b = w00 * single(image(row, col, 3)) + w10 * single(image(row + 1, col, 3)) + ...
                        w01 * single(image(row, col + 1, 3)) + w11 * single(image(row + 1, col + 1, 3));
                end

            end

            function [rgb, weight] = colorsOnCPU()
                %COLORSONCPU Colors and weights of all canvas pixels, without a GPU.
                %
                % Syntax
                %   [rgb, weight] = colorsOnCPU()
                %
                % Description
                %   Uses the same formulas as colorAt.
                %
                % Outputs
                %   rgb    - Bilinear colors in [0,1].
                %   weight - Blending weights, 0 outside the image.
                [u, v, weight] = project(sx, cx, cy, sy, cz);
                rgb = zeros([size(weight), 3], 'single');
                shown = true(size(weight));
                if ~extend, shown = weight > 0; end
                if ~any(shown, 'all'), return; end

                u = min(max((u(shown) - 0.5) * scaleU + 0.5, 1), lastCol + 1);
                v = min(max((v(shown) - 0.5) * scaleV + 0.5, 1), lastRow + 1);
                col = max(min(floor(u), lastCol), 1); row = max(min(floor(v), lastRow), 1);
                u = u - col; v = v - row;
                first = double(row) + (double(col) - 1) * hs; % linear index, too large for single

                for channel = 1:3
                    k = first + (channel - 1) * hs * ws;
                    layer = zeros(size(weight), 'single');
                    layer(shown) = ((1 - u) .* ((1 - v) .* single(image(k)) + v .* single(image(k + 1))) + ...
                        u .* ((1 - v) .* single(image(k + hs)) + v .* single(image(k + hs + 1)))) * toUnit;
                    rgb(:, :, channel) = layer;
                end

            end

        end
    end

    methods (Access = private)
        function [sx, cx, cy, sy, cz, visible] = canvasRays(obj, origin, x, y, useGPU)
            %CANVASRAYS Viewing rays of canvas pixels, see Projection.toRays.
            %
            % Syntax
            %   [sx, cx, cy, sy, cz, visible] = obj.canvasRays(origin, x, y, useGPU)
            %
            % Inputs
            %   origin - Surface position of the first pixel.
            %   x, y   - Pixel columns and rows.
            %   useGPU - true: compute round projections on the GPU.
            %
            % Outputs
            %   sx, cx, cy, sy, cz, visible - Single precision, see Projection.

            arguments
                obj (1, 1)
                origin (1, 2) double
                x (1, :) double
                y (:, 1) double
                useGPU (1, 1) logical
            end

            a = origin(1) + (x - 1) / obj.Scale(1);
            b = origin(2) + (y - 1) / obj.Scale(2);
            if obj.Projection.IsTransposed, [a, b] = deal(b, a); end
            [sx, cx, cy, sy, cz, visible] = obj.Projection.toRays(a, b, useGPU);
            sx = single(sx); cx = single(cx); cy = single(cy); sy = single(sy); cz = single(cz);
        end
    end
end

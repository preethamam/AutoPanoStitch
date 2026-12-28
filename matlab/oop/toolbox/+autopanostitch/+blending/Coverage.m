classdef Coverage
    %COVERAGE Where the images lie on a canvas, on a coarse grid.
    %
    % Syntax
    %   coverage = autopanostitch.blending.Coverage(canvas, useGPU)
    %   boxes = coverage.boxes(rowLimits, colLimits)
    %
    % Inputs
    %   canvas - Canvas object.
    %   useGPU - true: compute on the GPU.
    %
    % See also: autopanostitch.rendering.Canvas

    properties (SetAccess = immutable)
        % Columns and rows of the grid
        X (1, :) double
        Y (1, :) double
        % Grid points inside each image, numel(Y)-by-numel(X)-by-N
        Mask (:, :, :) logical
        % Largest grid spacing [x y]
        Step (1, 2) double
    end

    methods
        function obj = Coverage(canvas, useGPU)
            arguments
                canvas (1, 1) autopanostitch.rendering.Canvas
                useGPU (1, 1) logical
            end

            x = unique(round(linspace(1, canvas.Size(2), min(canvas.Size(2), 512))));
            y = unique(round(linspace(1, canvas.Size(1), min(canvas.Size(1), 512))));
            N = size(canvas.ToImage, 3);
            mask = false(numel(y), numel(x), N);

            for i = 1:N
                [~, weight] = canvas.warp([], i, x, y, UseGPU = useGPU, Feather = false);
                mask(:, :, i) = gather(weight > 0);
            end

            obj.X = x; obj.Y = y; obj.Mask = mask;
            obj.Step = [max([diff(x), 0]), max([diff(y), 0])];
        end

        function boxes = boxes(obj, rowLimits, colLimits)
            %BOXES Bounding box of every image inside a part of the canvas.
            %
            % Syntax
            %   boxes = obj.boxes(rowLimits, colLimits)
            %
            % Inputs
            %   rowLimits - [first last] canvas row.
            %   colLimits - [first last] canvas column.
            %
            % Outputs
            %   boxes - N-by-4 [firstRow lastRow firstCol lastCol] on the canvas, at most
            %           one grid step too large. Zeros: the image is not visible there.

            arguments
                obj (1, 1)
                rowLimits (1, 2) double
                colLimits (1, 2) double
            end

            x = obj.X; y = obj.Y; step = obj.Step;
            inCols = find(x >= colLimits(1) - step(1) & x <= colLimits(2) + step(1));
            inRows = find(y >= rowLimits(1) - step(2) & y <= rowLimits(2) + step(2));
            N = size(obj.Mask, 3);
            boxes = zeros(N, 4);
            if isempty(inCols) || isempty(inRows), return; end

            part = obj.Mask(inRows, inCols, :);
            rows = reshape(any(part, 2), numel(inRows), N);
            cols = reshape(any(part, 1), numel(inCols), N);

            for i = find(any(rows, 1))
                r = inRows([find(rows(:, i), 1), find(rows(:, i), 1, 'last')]);
                c = inCols([find(cols(:, i), 1), find(cols(:, i), 1, 'last')]);
                box = [max(y(r(1)) - step(2), rowLimits(1)), min(y(r(2)) + step(2), rowLimits(2)), ...
                    max(x(c(1)) - step(1), colLimits(1)), min(x(c(2)) + step(1), colLimits(2))];
                if box(1) <= box(2) && box(3) <= box(4), boxes(i, :) = box; end
            end

        end
    end
end

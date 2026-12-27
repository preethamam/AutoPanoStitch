classdef GridTools
    %GRIDTOOLS Helpers for images that cover parts of a canvas.

    methods (Static)
        function S = sampleClamped(A, xA, yA, x, y, like)
            %SAMPLECLAMPED Linear interpolation on a grid; repeats the edge values.
            %
            % Syntax
            %   S = obj.sampleClamped(A, xA, yA, x, y, like)
            %
            % Inputs
            %   A      - Matrix of samples.
            %   xA, yA - Positions of the columns and rows of A (evenly spaced, increasing).
            %   x, y   - Positions of the output columns and rows.
            %   like   - Single scalar or gpuArray scalar; S is stored on the same device.
            %
            % Outputs
            %   S - numel(y)-by-numel(x) single matrix.

            arguments
                A (:, :) {mustBeNumericOrLogical}
                xA (1, :) double
                yA (1, :) double
                x (1, :) double
                y (1, :) double
                like (1, 1) {mustBeNumeric}
            end

            % Columns and rows separately
            [r, fr] = autopanostitch.internal.GridTools.gridPosition(yA, y); [c, fc] = autopanostitch.internal.GridTools.gridPosition(xA, x);
            fr = cast(fr(:), 'like', like); fc = cast(fc, 'like', like);
            A = cast(A, 'like', like);
            A = A(r, :) .* (1 - fr) + A(min(r + 1, end), :) .* fr;
            S = A(:, c) .* (1 - fc) + A(:, min(c + 1, end)) .* fc;
        end

        function [both, ri, ci, rj, cj, rows, cols] = commonArea(a, b)
            %COMMONAREA Find the overlap of two warped images.
            %
            % Syntax
            %   [both, ri, ci, rj, cj, rows, cols] = obj.commonArea(a, b)
            %
            % Inputs
            %   a, b - Structs with the fields rows, cols (positions on a common grid) and
            %          mask (logical, true inside the image).
            %
            % Outputs
            %   both       - Logical, true where both images are visible; [] if their boxes
            %                do not meet.
            %   ri, ci     - Rows and columns of the common box inside a.
            %   rj, cj     - The same rows and columns inside b.
            %   rows, cols - The same rows and columns on the common grid.

            arguments
                a (1, 1) struct
                b (1, 1) struct
            end

            both = []; [ri, ci, rj, cj, rows, cols] = deal([]);
            if isempty(a.rows) || isempty(b.rows), return; end

            rows = max(a.rows(1), b.rows(1)):min(a.rows(end), b.rows(end));
            cols = max(a.cols(1), b.cols(1)):min(a.cols(end), b.cols(end));
            if isempty(rows) || isempty(cols), return; end

            ri = rows - a.rows(1) + 1; ci = cols - a.cols(1) + 1;
            rj = rows - b.rows(1) + 1; cj = cols - b.cols(1) + 1;
            both = a.mask(ri, ci) & b.mask(rj, cj);
        end
    end

    methods (Static, Access = private)
        function [k, f] = gridPosition(grid, q)
            %GRIDPOSITION Locate positions between the points of an even grid.
            %
            % Syntax
            %   [k, f] = obj.gridPosition(grid, q)
            %
            % Inputs
            %   grid - Evenly spaced, increasing positions; a single point is allowed.
            %   q    - Query positions; values outside the grid move to its ends.
            %
            % Outputs
            %   k - Index of the grid point before each query position.
            %   f - Distance to that point in grid steps, in [0,1].

            arguments
                grid (1, :) double
                q (1, :) double
            end

            k = ones(size(q)); f = zeros(size(q));
            if numel(grid) < 2, return; end

            q = min(max(q, grid(1)), grid(end));
            step = grid(2) - grid(1);
            k = min(max(floor((q - grid(1)) / step) + 1, 1), numel(grid) - 1);
            f = min(max((q - grid(k)) / step, 0), 1);
        end
    end
end

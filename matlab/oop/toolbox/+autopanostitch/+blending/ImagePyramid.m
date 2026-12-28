classdef ImagePyramid
    %IMAGEPYRAMID Steps of a Gaussian and Laplacian image pyramid.
    %
    % Description
    %   With sigma = 0, the steps use the filter [1 4 6 4 1] / 16, on the GPU as one
    %   kernel per pixel.

    methods (Static)
        function [margin, unit] = margin(bands, sigma)
            %MARGIN Pixels around a tile that can influence its multi-band result.
            %
            % Syntax
            %   [margin, unit] = autopanostitch.blending.ImagePyramid.margin(bands, sigma)
            %
            % Inputs
            %   bands - Number of pyramid bands.
            %   sigma - 0: 5-tap binomial filter | otherwise: Gaussian filter, then a
            %           bilinear reduction (see blendTile).
            %
            % Outputs
            %   margin - Margin in pixels.
            %   unit   - Size of one pixel of the coarsest band.

            arguments
                bands (1, 1) double {mustBeInteger, mustBePositive}
                sigma (1, 1) double {mustBeNonnegative}
            end

            unit = 2 ^ (bands - 1);
            margin = 4 * unit; % 2 pixels per band going down the pyramid and 2 going up
            if sigma > 0, margin = (2 * ceil(2 * sigma) + 4) * unit; end
        end

        function B = down(A, pad, sigma)
            %DOWN Blur and halve the size.
            %
            % Syntax
            %   B = autopanostitch.blending.ImagePyramid.down(A, pad, sigma)
            %
            % Inputs
            %   A     - Image or weight map with an even number of rows and columns.
            %   pad   - Border handling: 'replicate' or a constant (constant only for sigma = 0).
            %   sigma - 0: 5-tap binomial filter | otherwise: Gaussian filter.
            %
            % Outputs
            %   B - Filtered array of half the size.

            arguments
                A (:, :, :) {mustBeNumeric}
                pad
                sigma (1, 1) double {mustBeNonnegative}
            end

            if sigma > 0
                B = imresize(imgaussfilt(A, sigma, 'Padding', 'replicate'), 0.5, 'bilinear');
                return
            end

            if isgpuarray(A) && size(A, 3) == 3 && isequal(pad, 'replicate')
                B = autopanostitch.blending.ImagePyramid.downColor(A);
                return
            end

            k = [1 4 6 4 1] / 16;
            B = imfilter(A, k, pad);
            B = imfilter(B(:, 1:2:end, :), k', pad);
            B = B(1:2:end, :, :);
        end

        function B = up(A, sigma)
            %UP Double the size with the filter that matches pyramidDown.
            %
            % Syntax
            %   B = autopanostitch.blending.ImagePyramid.up(A, sigma)
            %
            % Inputs
            %   A     - Image.
            %   sigma - 0: 5-tap binomial filter | otherwise: bilinear interpolation.
            %
            % Outputs
            %   B - Array of twice the size.

            arguments
                A (:, :, :) {mustBeNumeric}
                sigma (1, 1) double {mustBeNonnegative}
            end

            if sigma > 0
                B = imresize(A, 2, 'bilinear');
                return
            end

            % Even samples: [1 6 1] / 8, odd samples: the mean of two neighbors
            [h, w, c] = size(A);
            A = A([1, 1:h, h], :, :);
            B = zeros(2 * h, w, c, 'like', A);
            B(1:2:end, :, :) = (A(1:h, :, :) + 6 * A(2:h + 1, :, :) + A(3:h + 2, :, :)) / 8;
            B(2:2:end, :, :) = (A(2:h + 1, :, :) + A(3:h + 2, :, :)) / 2;
            A = B(:, [1, 1:w, w], :);
            B = zeros(2 * h, 2 * w, c, 'like', A);
            B(:, 1:2:end, :) = (A(:, 1:w, :) + 6 * A(:, 2:w + 1, :) + A(:, 3:w + 2, :)) / 8;
            B(:, 2:2:end, :) = (A(:, 2:w + 1, :) + A(:, 3:w + 2, :)) / 2;
        end

        function total = addDetail(total, G, next, weight, sigma)
            %ADDDETAIL Add the weighted detail that one image has in one band.
            %
            % Syntax
            %   total = autopanostitch.blending.ImagePyramid.addDetail(total, G, next, weight, sigma)
            %
            % Description
            %   Is the same as total + (G - autopanostitch.blending.ImagePyramid.up(next, sigma)) .* weight, in one GPU
            %   pass.
            %
            % Inputs
            %   total  - Sum over the previous images, h-by-w-by-3.
            %   G      - Image at this band, h-by-w-by-3.
            %   next   - Image at the next band, half the size.
            %   weight - h-by-w weights.
            %   sigma  - Filter choice, see pyramidDown.
            %
            % Outputs
            %   total - Updated sum.

            arguments
                total (:, :, 3) {mustBeNumeric}
                G (:, :, 3) {mustBeNumeric}
                next (:, :, 3) {mustBeNumeric}
                weight (:, :) {mustBeNumeric}
                sigma (1, 1) double {mustBeNonnegative}
            end

            if sigma > 0 || ~isgpuarray(G)
                total = total + (G - autopanostitch.blending.ImagePyramid.up(next, sigma)) .* weight;
                return
            end

            [lastRow, lastCol, ~] = size(next);
            y = gpuArray(single(1:2 * lastRow))'; x = gpuArray(single(1:2 * lastCol));
            [r, g, b] = arrayfun(@detail, y, x, weight);
            total = cat(3, r, g, b);

            function [r, g, b] = detail(row, col, w)
                %DETAIL Updated sum of one pixel (GPU kernel).
                %
                % Syntax
                %   [r, g, b] = detail(row, col, w)
                %
                % Description
                %   Literal channel numbers make the array reads much faster than a
                %   variable.
                %
                % Inputs
                %   row, col - Pixel position.
                %   w        - Weight of the pixel.
                %
                % Outputs
                %   r, g, b - Updated sums.

                r = total(row, col, 1); g = total(row, col, 2); b = total(row, col, 3);

                if w ~= 0
                    i = ceil(row / 2); j = ceil(col / 2);
                    i0 = max(i - 1, 1); i2 = min(i + 1, lastRow); j0 = max(j - 1, 1); j2 = min(j + 1, lastCol);
                    a0 = single(0.125); a1 = single(0.75); a2 = a0; % odd positions: [1 6 1] / 8
                    if 2 * i == row, a0 = single(0); a1 = single(0.5); a2 = a1; end % between two samples
                    b0 = single(0.125); b1 = single(0.75); b2 = b0;
                    if 2 * j == col, b0 = single(0); b1 = single(0.5); b2 = b1; end
                    r = r + w * (G(row, col, 1) - (b0 * (a0 * next(i0, j0, 1) + a1 * next(i, j0, 1) + a2 * next(i2, j0, 1)) + ...
                        b1 * (a0 * next(i0, j, 1) + a1 * next(i, j, 1) + a2 * next(i2, j, 1)) + ...
                        b2 * (a0 * next(i0, j2, 1) + a1 * next(i, j2, 1) + a2 * next(i2, j2, 1))));
                    g = g + w * (G(row, col, 2) - (b0 * (a0 * next(i0, j0, 2) + a1 * next(i, j0, 2) + a2 * next(i2, j0, 2)) + ...
                        b1 * (a0 * next(i0, j, 2) + a1 * next(i, j, 2) + a2 * next(i2, j, 2)) + ...
                        b2 * (a0 * next(i0, j2, 2) + a1 * next(i, j2, 2) + a2 * next(i2, j2, 2))));
                    b = b + w * (G(row, col, 3) - (b0 * (a0 * next(i0, j0, 3) + a1 * next(i, j0, 3) + a2 * next(i2, j0, 3)) + ...
                        b1 * (a0 * next(i0, j, 3) + a1 * next(i, j, 3) + a2 * next(i2, j, 3)) + ...
                        b2 * (a0 * next(i0, j2, 3) + a1 * next(i, j2, 3) + a2 * next(i2, j2, 3))));
                end

            end

        end
    end

    methods (Static, Access = private)
        function B = downColor(A)
            %DOWNCOLOR Binomial filter of pyramidDown for color images on the GPU.
            %
            % Syntax
            %   B = autopanostitch.blending.ImagePyramid.downColor(A)
            %
            % Description
            %   Computes only the pixels that are kept.
            %
            % Inputs
            %   A - h-by-w-by-3 gpuArray with an even number of rows and columns.
            %
            % Outputs
            %   B - Filtered array of half the size.

            arguments
                A (:, :, 3) {mustBeNumeric}
            end

            [h, w, ~] = size(A);
            h = single(h); w = single(w);
            [r, g, b] = arrayfun(@blur, gpuArray(single(1:2:h))', gpuArray(single(1:2:w)));
            B = cat(3, r, g, b);

            function [r, g, b] = blur(i, j)
                %BLUR Filtered value at one pixel (GPU kernel).
                %
                % Syntax
                %   [r, g, b] = blur(i, j)
                %
                % Inputs
                %   i, j - Row and column in A.
                %
                % Outputs
                %   r, g, b - Weighted mean of the 5-by-5 neighborhood.
                i1 = max(i - 2, 1); i2 = max(i - 1, 1); i4 = min(i + 1, h); i5 = min(i + 2, h);
                r = single(0); g = r; b = r;

                for step = -2:2
                    col = min(max(j + step, 1), w);
                    k = single(6 / 256);
                    if step == -2 || step == 2, k = single(1 / 256); end
                    if step == -1 || step == 1, k = single(4 / 256); end
                    r = r + k * (A(i1, col, 1) + A(i5, col, 1) + 4 * (A(i2, col, 1) + A(i4, col, 1)) + 6 * A(i, col, 1));
                    g = g + k * (A(i1, col, 2) + A(i5, col, 2) + 4 * (A(i2, col, 2) + A(i4, col, 2)) + 6 * A(i, col, 2));
                    b = b + k * (A(i1, col, 3) + A(i5, col, 3) + 4 * (A(i2, col, 3) + A(i4, col, 3)) + 6 * A(i, col, 3));
                end

            end

        end
    end
end

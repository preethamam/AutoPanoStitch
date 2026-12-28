classdef ShumSzeliskiFocal < autopanostitch.adjustment.FocalEstimator
    %SHUMSZELISKIFOCAL Focal length from single homographies after Shum and Szeliski.
    %
    % See also: autopanostitch.adjustment.FocalEstimator

    properties (Constant)
        Label = 'Estimated focal length Shum–Szeliski (single homography H)'
    end

    methods
        function f = estimate(obj, pairs, imageSizes)
            %ESTIMATE Focal length with the method of Shum and Szeliski.
            %
            % Syntax
            %   f = obj.estimate(pairs, imageSizes)
            %
            % Inputs
            %   pairs      - Struct array of image pairs, see initializeCameraMatrices.
            %   imageSizes - N-by-3 array [height width channels].
            %
            % Outputs
            %   f - Median over all pairs in both directions, NaN if no pair gives one.

            arguments
                obj (1, 1)
                pairs (1, :) struct
                imageSizes (:, 3) double
            end

            f = nan(numel(pairs), 2);

            for p = 1:numel(pairs)
                H = obj.normalizeDeterminant(autopanostitch.adjustment.LinkGeometry.centered(pairs(p).H, imageSizes(pairs(p).i, :), imageSizes(pairs(p).j, :)));
                if ~isempty(H), f(p, :) = [obj.fromHomography(H), obj.fromHomography(inv(H))]; end
            end

            f = median(f(isfinite(f) & f > 0 & f < 5e4)); % sanity cap
        end
    end

    methods (Static, Access = private)
        function f = fromHomography(H)
            %FROMHOMOGRAPHY Estimate focal length from a single homography
            %
            % Syntax
            %   f = obj.fromHomography(H)
            %
            % Description
            %   Computes an estimate of the focal length (in pixels) from a single
            %   3-by-3 homography matrix. The method follows Shum & Szeliski-style
            %   algebraic constraints and returns NaN when a valid estimate cannot be
            %   derived from the provided matrix.
            %
            % Inputs
            %   H  - 3-by-3 numeric homography matrix (may be unnormalized).
            %
            % Outputs
            %   f  - Scalar focal length estimate in pixels (double). Returns NaN
            %        if the estimate is invalid or cannot be computed.

            % Reference: Shum, HY., Szeliski, R. (2001). Construction of
            % Panoramic Image Mosaics with Global and Local Alignment.
            % In: Benosman, R., Kang, S.B. (eds) Panoramic Vision.
            % Monographs in Computer Science. Springer, New York,
            % NY. https://doi.org/10.1007/978-1-4757-3482-9_13

            arguments
                H (3, 3) double {mustBeFinite}
            end

            if isempty(H)
                f = NaN; return;
            end

            % --- f1 ---
            d1 = H(3, 1) * H(3, 2);
            d2 = (H(3, 2) - H(3, 1)) * (H(3, 2) + H(3, 1));
            v1 =- (H(1, 1) * H(1, 2) + H(2, 1) * H(2, 2)) / d1;
            v2 = (H(1, 1) ^ 2 + H(2, 1) ^ 2 - H(1, 2) ^ 2 - H(2, 2) ^ 2) / d2;

            if v1 < v2
                tmp = v1; v1 = v2; v2 = tmp;
            end

            if v1 > 0 && v2 > 0
                f1 = sqrt(v1 * (abs(d1) > abs(d2)) + v2 * (abs(d1) <= abs(d2)));
            elseif v1 > 0
                f1 = sqrt(v1);
            else
                f = NaN; return;
            end

            % --- f0 ---
            d1 = H(1, 1) * H(2, 1) + H(1, 2) * H(2, 2);
            d2 = H(1, 1) ^ 2 + H(1, 2) ^ 2 - H(2, 1) ^ 2 - H(2, 2) ^ 2;
            v1 = -H(1, 3) * H(2, 3) / d1;
            v2 = (H(2, 3) ^ 2 - H(1, 3) ^ 2) / d2;

            if v1 < v2
                tmp = v1; v1 = v2; v2 = tmp;
            end

            if v1 > 0 && v2 > 0
                f0 = sqrt(v1 * (abs(d1) > abs(d2)) + v2 * (abs(d1) <= abs(d2)));
            elseif v1 > 0
                f0 = sqrt(v1);
            else
                f = NaN; return;
            end

            f = sqrt(f1 * f0); % geometric mean
        end
    end
end

classdef ConstraintFocal < autopanostitch.adjustment.FocalEstimator
    %CONSTRAINTFOCAL Focal length from the constraints on the image of the absolute conic.
    %
    % See also: autopanostitch.adjustment.FocalEstimator

    properties (Constant)
        Label = 'Estimated focal length (robust)'
    end

    methods
        function f = estimate(obj, pairs, imageSizes)
            %ESTIMATE Focal length from the constraints on w = 1/f^2.
            %
            % Syntax
            %   f = obj.estimate(pairs, imageSizes)
            %
            % Inputs
            %   pairs      - Struct array of image pairs, see initializeCameraMatrices.
            %   imageSizes - N-by-3 array [height width channels].
            %
            % Outputs
            %   f - Median focal length in pixels, NaN if no pair gives one.

            arguments
                obj (1, 1)
                pairs (1, :) struct
                imageSizes (:, 3) double
            end

            ws = [];

            for pair = pairs
                H = obj.normalizeDeterminant(autopanostitch.adjustment.LinkGeometry.centered(pair.H, imageSizes(pair.i, :), imageSizes(pair.j, :)));
                if isempty(H), continue, end

                % Constraints with omega = diag(1/f^2, 1/f^2, 1)
                h1 = H(:, 1); h2 = H(:, 2);
                denominators = [h1(1) * h2(1) + h1(2) * h2(2), (h1(1) ^ 2 + h1(2) ^ 2) - (h2(1) ^ 2 + h2(2) ^ 2)];
                w = [-(h1(3) * h2(3)), h2(3) ^ 2 - h1(3) ^ 2] ./ denominators;
                ws = [ws, w(abs(denominators) > eps & isfinite(w) & w > 0)]; %#ok<AGROW>
            end

            % Remove outliers (median absolute deviation) and implausible values
            tolerance = 3 * mad(ws, 1);
            if tolerance == 0, tolerance = 1e-6 * max(1, median(ws)); end
            f = 1 ./ sqrt(ws(abs(ws - median(ws)) <= tolerance));
            longSide = median(max(imageSizes, [], 2));
            f = median(f(f >= 0.3 * longSide & f <= 6 * longSide));
        end
    end
end

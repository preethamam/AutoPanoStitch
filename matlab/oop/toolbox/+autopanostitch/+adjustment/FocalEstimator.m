classdef (Abstract) FocalEstimator
    %FOCALESTIMATOR Start value of the focal length from the homographies.
    %
    % See also: autopanostitch.adjustment.CameraInitializer

    properties (Abstract, Constant)
        % Text for the messages
        Label
    end

    methods (Abstract)
        % Focal length of the cameras.
        %
        % Inputs
        %   pairs      - Struct array, see LinkGeometry
        %   imageSizes - N-by-3 sizes [height width channels]
        %
        % Outputs
        %   f - Focal length in pixels, NaN if it cannot be estimated
        f = estimate(obj, pairs, imageSizes)
    end

    methods (Static)
        function estimator = create(name)
            %CREATE Estimator chosen by the setting Adjustment.FocalMethod.
            %
            % Syntax
            %   estimator = FocalEstimator.create(name)
            %
            % Inputs
            %   name - "shumSzeliskiOneHPaper" | "wConstraint".
            %
            % Outputs
            %   estimator - Object of a subclass.

            arguments
                name (1, 1) string {mustBeMember(name, ["shumSzeliskiOneHPaper", "wConstraint"])}
            end

            if name == "wConstraint"
                estimator = autopanostitch.adjustment.ConstraintFocal();
            else
                estimator = autopanostitch.adjustment.ShumSzeliskiFocal();
            end
        end

        function H = normalizeDeterminant(H)
            %NORMALIZEDETERMINANT Scale a homography to determinant 1.
            %
            % Syntax
            %   H = obj.normalizeDeterminant(H)
            %
            % Inputs
            %   H - 3-by-3 homography.
            %
            % Outputs
            %   H - Scaled homography, [] if it is degenerate.

            arguments
                H (3, 3) double
            end

            d = det(H);

            if isfinite(d) && d ~= 0
                H = H / (sign(d) * nthroot(abs(d), 3));
            else
                H = [];
            end

        end
    end
end

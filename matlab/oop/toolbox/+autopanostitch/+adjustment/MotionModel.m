classdef (Abstract) MotionModel
    %MOTIONMODEL Kind of homography between the images of a flat scan.
    %
    % Description
    %   A small change of a homography is H * (I + sum of phi(k) * sigma(k) * B(:,:,k)).
    %   Subclasses set the matrices B and the scales sigma.
    %
    % See also: autopanostitch.adjustment.FlatAdjuster, autopanostitch.adjustment.HomographyOptimizer

    properties (Abstract, Constant)
        % Name for messages
        Name
        % Name of the setting Panorama.CameraMotion
        FlatMotion
        % Parameters per image
        NumParams
    end

    methods (Abstract)
        % Basis of small changes and their scales.
        %
        % Inputs
        %   sp - Prior standard deviation of the parameters
        %   s  - Typical image size in pixels
        %
        % Outputs
        %   B     - 3-by-3-by-P matrices, one per parameter
        %   sigma - 1-by-P scales of the parameters
        [B, sigma] = basis(obj, sp, s)

        % Least-squares fit of the model to matched points.
        %
        % Inputs
        %   u - M-by-2 points in the first image
        %   X - M-by-2 matched points in the second image
        %
        % Outputs
        %   H - 3-by-3 transform from u to X
        H = fitPoints(obj, u, X)
    end

    methods (Static)
        function models = simplerThan(motion, withTranslation)
            %SIMPLERTHAN A flat motion followed by the simpler ones to fall back on.
            %
            % Syntax
            %   models = MotionModel.simplerThan(motion)
            %   models = MotionModel.simplerThan(motion, withTranslation)
            %
            % Inputs
            %   motion          - Name of a flat motion.
            %   withTranslation - true: end with the translation as well (default false).
            %
            % Outputs
            %   models - Cell array of MotionModel objects.

            arguments
                motion (1, 1) string {mustBeMember(motion, ["planarPerspective", "planarSkew", "planar", "translation"])}
                withTranslation (1, 1) logical = false
            end

            all = {autopanostitch.adjustment.ProjectiveMotion(), autopanostitch.adjustment.AffineMotion(), ...
                autopanostitch.adjustment.SimilarityMotion(), autopanostitch.adjustment.TranslationMotion()};
            first = find(cellfun(@(m) m.FlatMotion == motion, all));
            last = 3 + (withTranslation || motion == "translation");
            models = all(first:last);
        end
    end

    methods (Static, Access = protected)
        function E = unit(row, column)
            %UNIT 3-by-3 matrix with a single one.
            %
            % Syntax
            %   E = obj.unit(row, column)
            %
            % Inputs
            %   row, column - Position of the one.
            %
            % Outputs
            %   E - 3-by-3 matrix.

            arguments
                row (1, 1) double {mustBeInteger, mustBePositive}
                column (1, 1) double {mustBeInteger, mustBePositive}
            end

            E = zeros(3);
            E(row, column) = 1;
        end
    end
end

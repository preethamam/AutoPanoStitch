classdef (Abstract) MotionModel
    %MOTIONMODEL Kind of homography between the images of a flat scan.
    %
    % Description
    %   A small change of a homography is H * (I + sum of phi(k) * sigma(k) * B(:,:,k)).
    %   Subclasses set the matrices B and the scales sigma.
    %
    % See also: autopanostitch.internal.FlatAdjuster, autopanostitch.internal.HomographyOptimizer

    properties (Abstract, Constant)
        % Name for messages
        Name
        % Name of the setting Panorama.CameraMotion
        FlatMotion
        % Parameters per image
        NumParams
    end

    methods (Abstract)
        % Basis (3-by-3-by-P) and scales (1-by-P) for the prior sp and image size s
        [B, sigma] = basis(obj, sp, s)

        % Least-squares fit of the model from the points u to the points X (M-by-2)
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

            all = {autopanostitch.internal.ProjectiveMotion(), autopanostitch.internal.AffineMotion(), ...
                autopanostitch.internal.SimilarityMotion(), autopanostitch.internal.TranslationMotion()};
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

            E = zeros(3);
            E(row, column) = 1;
        end
    end
end

classdef ProjectiveMotion < autopanostitch.adjustment.MotionModel
    %PROJECTIVEMOTION Homography: camera that tilts.
    %
    % See also: autopanostitch.adjustment.MotionModel

    properties (Constant)
        Name = 'projective'
        FlatMotion = "planarPerspective"
        NumParams = 8
    end

    methods
        function [B, sigma] = basis(obj, sp, s)
            %BASIS Basis of small changes and their scales.
            %
            % Syntax
            %   [B, sigma] = obj.basis(sp, s)
            %
            % Inputs
            %   sp - Prior standard deviation of the parameters.
            %   s  - Typical image size in pixels.
            %
            % Outputs
            %   B     - 3-by-3-by-8 matrices, one per parameter.
            %   sigma - 1-by-8 scales of the parameters.

            arguments
                obj (1, 1)
                sp (1, 1) double
                s (1, 1) double
            end

            B = cat(3, obj.unit(1, 1), obj.unit(1, 2), obj.unit(1, 3), obj.unit(2, 1), obj.unit(2, 2), ...
                obj.unit(2, 3), obj.unit(3, 1), obj.unit(3, 2));
            sigma = [sp, sp, sp * s, sp, sp, sp * s, sp / s, sp / s];
        end

        function H = fitPoints(~, u, X)
            %FITPOINTS Least-squares fit to matched points.
            %
            % Syntax
            %   H = obj.fitPoints(u, X)
            %
            % Inputs
            %   u - M-by-2 points in the first image.
            %   X - M-by-2 matched points in the second image.
            %
            % Outputs
            %   H - 3-by-3 transform from u to X.

            arguments
                ~
                u (:, 2) double
                X (:, 2) double
            end

            H = fitgeotform2d(u, X, 'projective').A;
        end
    end
end

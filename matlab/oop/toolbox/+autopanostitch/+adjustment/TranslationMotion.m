classdef TranslationMotion < autopanostitch.adjustment.MotionModel
    %TRANSLATIONMOTION Shift only.
    %
    % See also: autopanostitch.adjustment.MotionModel

    properties (Constant)
        Name = 'translation'
        FlatMotion = "translation"
        NumParams = 2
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
            %   B     - 3-by-3-by-2 matrices, one per parameter.
            %   sigma - 1-by-2 scales of the parameters.

            arguments
                obj (1, 1)
                sp (1, 1) double
                s (1, 1) double
            end

            B = cat(3, obj.unit(1, 3), obj.unit(2, 3));
            sigma = [sp * s, sp * s];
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

            H = [eye(2), mean(X - u, 1)'; 0 0 1];
        end
    end
end

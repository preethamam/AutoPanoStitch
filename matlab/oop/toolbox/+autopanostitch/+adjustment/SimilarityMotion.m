classdef SimilarityMotion < autopanostitch.adjustment.MotionModel
    %SIMILARITYMOTION Similarity: shift, rotation and scale.
    %
    % See also: autopanostitch.adjustment.MotionModel

    properties (Constant)
        Name = 'similarity'
        FlatMotion = "planar"
        NumParams = 4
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
            %   B     - 3-by-3-by-4 matrices, one per parameter.
            %   sigma - 1-by-4 scales of the parameters.

            arguments
                obj (1, 1)
                sp (1, 1) double
                s (1, 1) double
            end

            B = cat(3, obj.unit(1, 1) + obj.unit(2, 2), obj.unit(2, 1) - obj.unit(1, 2), obj.unit(1, 3), obj.unit(2, 3));
            sigma = [sp, sp, sp * s, sp * s];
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

            % X = a*x - b*y + tx, Y = b*x + a*y + ty
            one = ones(size(u, 1), 1); zero = zeros(size(u, 1), 1);
            q = [u(:, 1), -u(:, 2), one, zero; u(:, 2), u(:, 1), zero, one] \ [X(:, 1); X(:, 2)];
            H = [q(1), -q(2), q(3); q(2), q(1), q(4); 0 0 1];
        end
    end
end

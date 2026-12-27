classdef SimilarityMotion < autopanostitch.internal.MotionModel
    %SIMILARITYMOTION Similarity: shift, rotation and scale.
    %
    % See also: autopanostitch.internal.MotionModel

    properties (Constant)
        Name = 'similarity'
        FlatMotion = "planar"
        NumParams = 4
    end

    methods
        function [B, sigma] = basis(obj, sp, s)
            %BASIS Basis of small changes and their scales, see MotionModel.

            B = cat(3, obj.unit(1, 1) + obj.unit(2, 2), obj.unit(2, 1) - obj.unit(1, 2), obj.unit(1, 3), obj.unit(2, 3));
            sigma = [sp, sp, sp * s, sp * s];
        end

        function H = fitPoints(~, u, X)
            %FITPOINTS Least-squares fit to matched points, see MotionModel.

            % X = a*x - b*y + tx, Y = b*x + a*y + ty
            one = ones(size(u, 1), 1); zero = zeros(size(u, 1), 1);
            q = [u(:, 1), -u(:, 2), one, zero; u(:, 2), u(:, 1), zero, one] \ [X(:, 1); X(:, 2)];
            H = [q(1), -q(2), q(3); q(2), q(1), q(4); 0 0 1];
        end
    end
end

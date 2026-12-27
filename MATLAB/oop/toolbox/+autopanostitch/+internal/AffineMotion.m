classdef AffineMotion < autopanostitch.internal.MotionModel
    %AFFINEMOTION Affine transform: shift, rotation, unequal scale and skew.
    %
    % See also: autopanostitch.internal.MotionModel

    properties (Constant)
        Name = 'affine'
        FlatMotion = "planarSkew"
        NumParams = 6
    end

    methods
        function [B, sigma] = basis(obj, sp, s)
            %BASIS Basis of small changes and their scales, see MotionModel.

            B = cat(3, obj.unit(1, 1), obj.unit(1, 2), obj.unit(1, 3), obj.unit(2, 1), obj.unit(2, 2), obj.unit(2, 3));
            sigma = [sp, sp, sp * s, sp, sp, sp * s];
        end

        function H = fitPoints(~, u, X)
            %FITPOINTS Least-squares fit to matched points, see MotionModel.

            T = [u, ones(size(u, 1), 1)] \ X; % 3-by-2
            H = [T'; 0 0 1];
        end
    end
end

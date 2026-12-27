classdef ProjectiveMotion < autopanostitch.internal.MotionModel
    %PROJECTIVEMOTION Homography: camera that tilts.
    %
    % See also: autopanostitch.internal.MotionModel

    properties (Constant)
        Name = 'projective'
        FlatMotion = "planarPerspective"
        NumParams = 8
    end

    methods
        function [B, sigma] = basis(obj, sp, s)
            %BASIS Basis of small changes and their scales, see MotionModel.

            B = cat(3, obj.unit(1, 1), obj.unit(1, 2), obj.unit(1, 3), obj.unit(2, 1), obj.unit(2, 2), ...
                obj.unit(2, 3), obj.unit(3, 1), obj.unit(3, 2));
            sigma = [sp, sp, sp * s, sp, sp, sp * s, sp / s, sp / s];
        end

        function H = fitPoints(~, u, X)
            %FITPOINTS Least-squares fit to matched points, see MotionModel.

            H = fitgeotform2d(u, X, 'projective').A;
        end
    end
end

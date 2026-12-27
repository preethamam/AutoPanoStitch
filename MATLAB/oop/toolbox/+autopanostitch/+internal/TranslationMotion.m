classdef TranslationMotion < autopanostitch.internal.MotionModel
    %TRANSLATIONMOTION Shift only.
    %
    % See also: autopanostitch.internal.MotionModel

    properties (Constant)
        Name = 'translation'
        FlatMotion = "translation"
        NumParams = 2
    end

    methods
        function [B, sigma] = basis(obj, sp, s)
            %BASIS Basis of small changes and their scales, see MotionModel.

            B = cat(3, obj.unit(1, 3), obj.unit(2, 3));
            sigma = [sp * s, sp * s];
        end

        function H = fitPoints(~, u, X)
            %FITPOINTS Least-squares fit to matched points, see MotionModel.

            H = [eye(2), mean(X - u, 1)'; 0 0 1];
        end
    end
end

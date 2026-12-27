classdef (Abstract) HomographyEstimator
    %HOMOGRAPHYESTIMATOR Robust fit of a transform to matched points.
    %
    % Syntax
    %   estimator = autopanostitch.HomographyEstimator.create(settings)
    %   [H, inliers, isFound] = estimator.estimate(points1, points2, stream)
    %
    % Description
    %   The transform maps points1 to points2.
    %
    % See also: autopanostitch.ImageMatcher, autopanostitch.settings.Verification

    properties (SetAccess = protected)
        Settings (1, 1) autopanostitch.settings.Verification
        % 'projective' | 'affine' | 'similarity' | 'rigid' | 'translation'
        TransformType (1, :) char {mustBeMember(TransformType, ...
            {'projective', 'affine', 'similarity', 'rigid', 'translation'})} = 'projective'
    end

    methods (Abstract)
        % Fit the transform; stream holds the random numbers, default: the global stream
        [H, inliers, isFound] = estimate(obj, points1, points2, stream)
    end

    methods (Static)
        function estimator = create(settings)
            %CREATE Estimator chosen by the settings group Verification.
            %
            % Syntax
            %   estimator = HomographyEstimator.create(settings)
            %
            % Inputs
            %   settings - Settings group Verification.
            %
            % Outputs
            %   estimator - Object of a subclass.

            arguments
                settings (1, 1) autopanostitch.settings.Verification
            end

            if settings.UseMATLAB
                estimator = autopanostitch.internal.LibraryEstimator(settings);
            elseif settings.Method == "ransac"
                estimator = autopanostitch.internal.RansacEstimator(settings);
            else
                estimator = autopanostitch.internal.MlesacEstimator(settings);
            end
        end
    end
end

classdef (Abstract) HomographyEstimator
    %HOMOGRAPHYESTIMATOR Robust fit of a transform to matched points.
    %
    % Syntax
    %   estimator = autopanostitch.verification.HomographyEstimator.create(settings)
    %   [H, inliers, isFound] = estimator.estimate(points1, points2, stream)
    %
    % Description
    %   The transform maps points1 to points2.
    %
    % See also: autopanostitch.verification.ImageMatcher, autopanostitch.settings.Verification

    properties (SetAccess = protected)
        Settings (1, 1) autopanostitch.settings.Verification
        % 'projective' | 'affine' | 'similarity' | 'rigid' | 'translation'
        TransformType (1, :) char {mustBeMember(TransformType, ...
            {'projective', 'affine', 'similarity', 'rigid', 'translation'})} = 'projective'
    end

    methods (Abstract)
        % Fit the transform.
        %
        % Inputs
        %   points1, points2 - M-by-2 matched points
        %   stream           - RandStream object (default: the global stream)
        %
        % Outputs
        %   H       - 3-by-3 transform from points1 to points2
        %   inliers - M-by-1 logical, matches that fit the transform
        %   isFound - true if a transform was found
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
                estimator = autopanostitch.verification.LibraryEstimator(settings);
            elseif settings.Method == "ransac"
                estimator = autopanostitch.verification.RansacEstimator(settings);
            else
                estimator = autopanostitch.verification.MlesacEstimator(settings);
            end
        end
    end
end

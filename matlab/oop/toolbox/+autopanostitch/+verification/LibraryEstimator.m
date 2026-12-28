classdef LibraryEstimator < autopanostitch.verification.HomographyEstimator
    %LIBRARYESTIMATOR Robust fit with estgeotform2d of MATLAB.
    %
    % Syntax
    %   estimator = autopanostitch.verification.LibraryEstimator(settings, transformType)
    %
    % Inputs
    %   settings      - Settings group Verification.
    %   transformType - See HomographyEstimator (default 'projective').
    %
    % See also: autopanostitch.verification.HomographyEstimator, estgeotform2d

    methods
        function obj = LibraryEstimator(settings, transformType)
            arguments
                settings (1, 1) autopanostitch.settings.Verification = autopanostitch.settings.Verification()
                transformType {mustBeTextScalar} = 'projective'
            end

            obj.Settings = settings;
            obj.TransformType = transformType;
        end

        function [H, inliers, isFound] = estimate(obj, points1, points2, stream)
            %ESTIMATE Fit the transform, see HomographyEstimator.
            %
            % Syntax
            %   [H, inliers, isFound] = obj.estimate(points1, points2, stream)
            %
            % Inputs
            %   points1, points2 - K-by-2 matched points.
            %   stream           - RandStream object (default: the global stream).
            %
            % Outputs
            %   H       - 3-by-3 transform from points1 to points2.
            %   inliers - K-by-1 logical.
            %   isFound - true if a transform was found.

            arguments
                obj (1, 1)
                points1 (:, 2) double
                points2 (:, 2) double
                stream (1, 1) RandStream = RandStream.getGlobalStream
            end

            previous = RandStream.setGlobalStream(stream); % estgeotform2d has no input for it
            restore = onCleanup(@() RandStream.setGlobalStream(previous));
            [model, inliers, status] = estgeotform2d(points1, points2, obj.TransformType, ...
                'Confidence', obj.Settings.Confidence, 'MaxNumTrials', obj.Settings.MaxTrials, ...
                'MaxDistance', obj.Settings.MaxDistance);
            H = model.A;
            isFound = status == 0;
        end
    end
end

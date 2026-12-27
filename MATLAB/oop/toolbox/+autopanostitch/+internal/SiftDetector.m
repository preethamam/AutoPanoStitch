classdef SiftDetector < autopanostitch.FeatureDetector
    %SIFTDETECTOR SIFT features of the Computer Vision Toolbox.
    %
    % Syntax
    %   detector = autopanostitch.internal.SiftDetector(settings)
    %
    % Inputs
    %   settings - Settings group Features.
    %
    % See also: autopanostitch.FeatureDetector

    properties (SetAccess = immutable)
        Settings (1, 1) autopanostitch.settings.Features
    end

    methods
        function obj = SiftDetector(settings)
            arguments
                settings (1, 1) autopanostitch.settings.Features = autopanostitch.settings.Features()
            end

            obj.Settings = settings;
        end
    end

    methods (Access = protected)
        function points = detect(obj, gray)
            %DETECT Find the interest points, see FeatureDetector.

            points = detectSIFTFeatures(gray, NumLayersInOctave = obj.Settings.LayersInOctave, ...
                ContrastThreshold = obj.Settings.ContrastThreshold, ...
                EdgeThreshold = obj.Settings.EdgeThreshold, Sigma = obj.Settings.Sigma);
        end
    end
end

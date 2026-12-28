classdef SiftDetector < autopanostitch.features.FeatureDetector
    %SIFTDETECTOR SIFT features of the Computer Vision Toolbox.
    %
    % Syntax
    %   detector = autopanostitch.features.SiftDetector(settings)
    %
    % Inputs
    %   settings - Settings group Features.
    %
    % See also: autopanostitch.features.FeatureDetector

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
            %DETECT Find the SIFT interest points.
            %
            % Syntax
            %   points = obj.detect(gray)
            %
            % Inputs
            %   gray - Grayscale image.
            %
            % Outputs
            %   points - Points object of the Computer Vision Toolbox.

            arguments
                obj (1, 1)
                gray (:, :) {mustBeNumeric}
            end

            points = detectSIFTFeatures(gray, NumLayersInOctave = obj.Settings.LayersInOctave, ...
                ContrastThreshold = obj.Settings.ContrastThreshold, ...
                EdgeThreshold = obj.Settings.EdgeThreshold, Sigma = obj.Settings.Sigma);
        end
    end
end

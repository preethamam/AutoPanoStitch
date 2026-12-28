classdef HarrisDetector < autopanostitch.features.FeatureDetector
    %HARRISDETECTOR Harris corner features.
    %
    % See also: autopanostitch.features.FeatureDetector

    methods (Access = protected)
        function points = detect(~, gray)
            %DETECT Find the Harris interest points.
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
                ~
                gray (:, :) {mustBeNumeric}
            end

            points = detectHarrisFeatures(gray);
        end
    end
end

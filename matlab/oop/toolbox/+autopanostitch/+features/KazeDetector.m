classdef KazeDetector < autopanostitch.features.FeatureDetector
    %KAZEDETECTOR KAZE features.
    %
    % See also: autopanostitch.features.FeatureDetector

    methods (Access = protected)
        function points = detect(~, gray)
            %DETECT Find the KAZE interest points.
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

            points = detectKAZEFeatures(gray);
        end
    end
end

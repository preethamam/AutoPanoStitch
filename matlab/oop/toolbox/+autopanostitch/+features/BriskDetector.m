classdef BriskDetector < autopanostitch.features.FeatureDetector
    %BRISKDETECTOR BRISK features.
    %
    % See also: autopanostitch.features.FeatureDetector

    methods (Access = protected)
        function points = detect(~, gray)
            %DETECT Find the BRISK interest points.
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

            points = detectBRISKFeatures(gray);
        end
    end
end

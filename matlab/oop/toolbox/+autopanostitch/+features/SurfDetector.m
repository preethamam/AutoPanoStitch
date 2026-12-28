classdef SurfDetector < autopanostitch.features.FeatureDetector
    %SURFDETECTOR SURF features.
    %
    % See also: autopanostitch.features.FeatureDetector

    methods (Access = protected)
        function points = detect(~, gray)
            %DETECT Find the SURF interest points.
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

            points = detectSURFFeatures(gray, 'NumOctaves', 8);
        end
    end
end

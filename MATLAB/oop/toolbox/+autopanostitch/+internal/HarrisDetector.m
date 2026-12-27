classdef HarrisDetector < autopanostitch.FeatureDetector
    %HARRISDETECTOR Harris corner features.
    %
    % See also: autopanostitch.FeatureDetector

    methods (Access = protected)
        function points = detect(~, gray)
            %DETECT Find the interest points, see FeatureDetector.

            points = detectHarrisFeatures(gray);
        end
    end
end

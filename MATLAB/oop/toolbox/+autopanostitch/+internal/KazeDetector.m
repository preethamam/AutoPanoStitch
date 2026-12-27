classdef KazeDetector < autopanostitch.FeatureDetector
    %KAZEDETECTOR KAZE features.
    %
    % See also: autopanostitch.FeatureDetector

    methods (Access = protected)
        function points = detect(~, gray)
            %DETECT Find the interest points, see FeatureDetector.

            points = detectKAZEFeatures(gray);
        end
    end
end

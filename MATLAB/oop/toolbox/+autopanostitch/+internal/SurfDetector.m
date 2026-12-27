classdef SurfDetector < autopanostitch.FeatureDetector
    %SURFDETECTOR SURF features.
    %
    % See also: autopanostitch.FeatureDetector

    methods (Access = protected)
        function points = detect(~, gray)
            %DETECT Find the interest points, see FeatureDetector.

            points = detectSURFFeatures(gray, 'NumOctaves', 8);
        end
    end
end

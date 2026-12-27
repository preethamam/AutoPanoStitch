classdef OrbDetector < autopanostitch.FeatureDetector
    %ORBDETECTOR ORB features.
    %
    % See also: autopanostitch.FeatureDetector

    methods (Access = protected)
        function points = detect(~, gray)
            %DETECT Find the interest points, see FeatureDetector.

            points = detectORBFeatures(gray);
        end
    end
end

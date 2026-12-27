classdef BriskDetector < autopanostitch.FeatureDetector
    %BRISKDETECTOR BRISK features.
    %
    % See also: autopanostitch.FeatureDetector

    methods (Access = protected)
        function points = detect(~, gray)
            %DETECT Find the interest points, see FeatureDetector.

            points = detectBRISKFeatures(gray);
        end
    end
end

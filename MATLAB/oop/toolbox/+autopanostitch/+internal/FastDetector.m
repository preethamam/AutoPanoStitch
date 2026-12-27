classdef FastDetector < autopanostitch.FeatureDetector
    %FASTDETECTOR FAST corner features.
    %
    % See also: autopanostitch.FeatureDetector

    methods (Access = protected)
        function points = detect(~, gray)
            %DETECT Find the interest points, see FeatureDetector.

            points = detectFASTFeatures(gray);
        end
    end
end

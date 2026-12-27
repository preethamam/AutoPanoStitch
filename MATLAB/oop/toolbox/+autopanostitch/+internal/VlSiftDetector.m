classdef VlSiftDetector < autopanostitch.FeatureDetector
    %VLSIFTDETECTOR SIFT features of the VLFeat library, which must be on the path.
    %
    % See also: autopanostitch.FeatureDetector

    methods (Access = protected)
        function [descriptors, keypoints] = extractGray(~, gray)
            %EXTRACTGRAY Find the features of a grayscale image, see FeatureDetector.

            [locations, descriptors] = vl_sift(single(gray), 'Octaves', 8);
            descriptors = descriptors';
            keypoints = zeros(0, 2);
            if ~isempty(locations), keypoints = double(locations(1:2, :)'); end
        end
    end
end

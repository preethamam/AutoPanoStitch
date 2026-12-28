classdef VlSiftDetector < autopanostitch.features.FeatureDetector
    %VLSIFTDETECTOR SIFT features of the VLFeat library, which must be on the path.
    %
    % See also: autopanostitch.features.FeatureDetector

    methods (Access = protected)
        function [descriptors, keypoints] = extractGray(~, gray)
            %EXTRACTGRAY Find the features of a grayscale image with vl_sift.
            %
            % Syntax
            %   [descriptors, keypoints] = obj.extractGray(gray)
            %
            % Inputs
            %   gray - Grayscale image.
            %
            % Outputs
            %   descriptors - K-by-128 matrix.
            %   keypoints   - K-by-2 positions [x y].

            arguments
                ~
                gray (:, :) {mustBeNumeric}
            end

            [locations, descriptors] = vl_sift(single(gray), 'Octaves', 8);
            descriptors = descriptors';
            keypoints = zeros(0, 2);
            if ~isempty(locations), keypoints = double(locations(1:2, :)'); end
        end
    end
end

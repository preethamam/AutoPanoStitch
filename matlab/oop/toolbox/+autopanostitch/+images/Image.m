classdef Image
    %IMAGE One input image with its features.
    %
    % Description
    %   The pixels are reduced to the size limits of the alignment. Positions are
    %   [x y], with the center of the first pixel at (1, 1).
    %
    % See also: autopanostitch.images.ImageSet

    properties
        % File name with extension
        Name (1, 1) string = ""
        % H-by-W-by-3 image, reduced to the size limits
        Pixels (:, :, :) {mustBeNumeric} = uint8([])
        % Image at its original size, empty unless it is needed for rendering
        Original (:, :, :) {mustBeNumeric} = uint8([])
        % [height width channels] of Pixels
        Size (1, 3) double = [0 0 0]
        % K-by-2 positions of the features
        Keypoints (:, :) double = zeros(0, 2)
        % K-by-D matrix or binaryFeatures object; released after matching
        Descriptors = []
    end
end

function image = resizeImageToLimits(image, maxHeight, maxWidth)
    %RESIZEIMAGETOLIMITS Reduce an image that is larger than the size limits.
    %
    % Syntax
    %   image = resizeImageToLimits(image, maxHeight, maxWidth)
    %
    % Description
    %   Both sides are scaled by one factor, so images of a set can end up with
    %   different sizes. They are not stretched to a common size: that would make
    %   the pixels non-square and break the rotation + focal length camera model
    %   (K = [f 0 cx; 0 f cy; 0 0 1]), which shows up as ghosting and smeared seams.
    %
    % Inputs
    %   image     - h-by-w or h-by-w-by-c image.
    %   maxHeight - Largest height in pixels, Inf for no limit.
    %   maxWidth  - Largest width in pixels, Inf for no limit.
    %
    % Outputs
    %   image - Reduced image; unchanged if it is within the limits.
    %
    % See also: loadImages, imresize

    arguments
        image (:, :, :) {mustBeNumeric, mustBeNonempty}
        maxHeight (1, 1) double {mustBePositive}
        maxWidth (1, 1) double {mustBePositive}
    end

    scale = min(maxHeight / size(image, 1), maxWidth / size(image, 2));
    if scale < 1, image = imresize(image, scale, 'bicubic'); end
end

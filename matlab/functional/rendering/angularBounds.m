function [thetaMin, thetaMax, low, high] = angularBounds(cams, imgSize, vertical)
    %ANGULARBOUNDS Horizontal and vertical range that the images cover.
    %
    % Syntax
    %   [thetaMin, thetaMax, low, high] = angularBounds(cams, imgSize)
    %   [thetaMin, thetaMax, low, high] = angularBounds(cams, imgSize, 'height')
    %
    % Inputs
    %   cams     - Struct array of camera parameters (K, R world-to-camera).
    %   imgSize  - N-by-3 array of per-image sizes.
    %   vertical - 'angle' (default): elevation in radians | 'height': its tangent,
    %              the height on a cylinder of radius 1.
    %
    % Outputs
    %   thetaMin, thetaMax - Azimuth bounds (radians).
    %   low, high          - Vertical bounds; down is positive.
    %
    % Notes
    %   - The azimuth is cut at +/-180 deg. Call moveSeamToGap first when the
    %     images may cross it.
    %
    % See also: imageRays, moveSeamToGap, viewToward

    arguments
        cams struct
        imgSize (:, 3) {mustBeNumeric}
        vertical {mustBeMember(vertical, {'angle', 'height'})} = 'angle'
    end

    rays = reshape(imageRays(cams, imgSize), 3, []);
    [thetaMin, thetaMax] = bounds(atan2(rays(1, :), rays(3, :)));
    radius = hypot(rays(1, :), rays(3, :));

    if strcmp(vertical, 'height')
        [low, high] = bounds(rays(2, :) ./ radius);
    else
        [low, high] = bounds(atan2(rays(2, :), radius));
    end

end

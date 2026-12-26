function Rview = viewToward(cams, imgSize, pitch)
    %VIEWTOWARD View without roll towards the middle azimuth of the panorama.
    %
    % Syntax
    %   Rview = viewToward(cams, imgSize)
    %   Rview = viewToward(cams, imgSize, pitch)
    %
    % Description
    %   Looks at the middle elevation as well, or up or down by the angle pitch.
    %
    % Inputs
    %   cams    - Struct array of camera parameters (K, R world-to-camera).
    %   imgSize - N-by-3 array of per-image sizes.
    %   pitch   - Elevation in radians, positive: down (default: middle).
    %
    % Outputs
    %   Rview   - 3-by-3 world->view rotation.
    %
    % See also: angularBounds, moveSeamToGap, panoramaCanvas

    arguments
        cams struct
        imgSize (:, 3) {mustBeNumeric}
        pitch (1, 1) double = NaN
    end

    % Bounds must not wrap at +/-180 deg. The returned view is expressed in the
    % original world frame: undo the azimuth shift through the first camera.
    shifted = moveSeamToGap(cams, imgSize);
    [thetaMin, thetaMax, phiMin, phiMax] = angularBounds(shifted, imgSize);

    t = (thetaMin + thetaMax) / 2; p = (phiMin + phiMax) / 2;
    if ~isnan(pitch), p = pitch; end
    Rview = [cos(t), 0, -sin(t); ...
                 -sin(p) * sin(t), cos(p), -sin(p) * cos(t); ...
                 cos(p) * sin(t), sin(p), cos(p) * cos(t)];
    Rview = Rview * shifted(1).R' * cams(1).R;
end

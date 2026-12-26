function cams = moveSeamToGap(cams, imgSize)
    %MOVESEAMTOGAP Rotate the world about +Y so the canvas cut lies in a gap.
    %
    % Syntax
    %   cams = moveSeamToGap(cams, imgSize)
    %
    % Description
    %   Finds the widest range of azimuth that no image covers and turns all
    %   cameras about the vertical (Y) axis so that this range is centered on
    %   theta = +/-180 deg, where the cylindrical/spherical canvas is cut.
    %   Otherwise a panorama of slightly less than 360 deg is cut through an image
    %   and the empty range shows up as a black band inside the canvas.
    %   Cameras are returned unchanged when there is no gap (closed 360 deg
    %   panorama) or when the cut already lies in an uncovered range.
    %
    % Inputs
    %   cams    - Struct array of camera parameters (K, R world-to-camera).
    %   imgSize - N-by-3 array of per-image sizes.
    %
    % Outputs
    %   cams - Cameras with R replaced by R * Ry (relative poses unchanged).
    %
    % See also: angularBounds, imageRays, panoramaCanvas

    arguments
        cams struct
        imgSize (:, 3) {mustBeNumeric}
    end

    nBins = 3600; % 0.1 deg azimuth bins, bin 1 starts at -180 deg
    binW = 2 * pi / nBins;
    covered = false(1, nBins);

    for i = 1:numel(cams)
        rays = imageRays(cams(i), imgSize(i, :));
        theta = atan2(rays(1, :), rays(3, :));

        % Azimuth interval of this image, measured from its optical axis
        thetaC = atan2(cams(i).R(3, 1), cams(i).R(3, 3));
        rel = mod(theta - thetaC + pi, 2 * pi) - pi;
        b = floor((thetaC + min(rel) + pi) / binW):floor((thetaC + max(rel) + pi) / binW);
        covered(mod(b, nBins) + 1) = true;
    end

    if all(covered) || ~any(covered) || ~(covered(1) && covered(end))
        return
    end

    % Widest circular run of uncovered bins (bin 1 is covered: no wrap-around)
    d = diff([false, ~covered, false]);
    runStart = find(d == 1); runEnd = find(d == -1) - 1;
    [~, k] = max(runEnd - runStart);
    gapCenter = (runStart(k) + runEnd(k) - 1) / 2 * binW + binW / 2 - pi;

    % New azimuth = old azimuth + a, with gapCenter + a = pi
    a = pi - gapCenter;
    Ry = [cos(a), 0, sin(a); 0, 1, 0; -sin(a), 0, cos(a)];

    for i = 1:numel(cams)
        cams(i).R = cams(i).R * Ry';
    end

end

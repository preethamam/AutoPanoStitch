function rays = imageRays(cams, imgSize, edgePoints)
    %IMAGERAYS World directions of sample points in every image.
    %
    % Syntax
    %   rays = imageRays(cams, imgSize, edgePoints)
    %
    % Inputs
    %   cams       - Struct array of camera parameters (K, R world-to-camera).
    %   imgSize    - N-by-3 array of per-image sizes.
    %   edgePoints - Number of extra points on each image edge.
    %
    % Outputs
    %   rays - 3-by-P-by-N directions (not normalized): a 48-by-32 grid and the
    %          edge points of each image.
    %
    % See also: angularBounds, panoramaCanvas

    arguments
        cams struct
        imgSize (:, 3) {mustBeNumeric}
        edgePoints (1, 1) double {mustBeInteger, mustBeNonnegative} = 0
    end

    rays = zeros(3, 48 * 32 + 4 * edgePoints, numel(cams));

    for i = 1:numel(cams)
        H = imgSize(i, 1); W = imgSize(i, 2);
        [u, v] = meshgrid(linspace(1, W, 48), linspace(1, H, 32));
        xe = linspace(1, W, edgePoints); ye = linspace(1, H, edgePoints);
        low = ones(1, edgePoints);
        u = [u(:)', xe, xe, low, W * low]; v = [v(:)', low, H * low, ye, ye];
        rays(:, :, i) = cams(i).R' * (cams(i).K \ [u; v; ones(1, numel(u))]);
    end

end

function [cameras, imageSizes, keypoints, links] = syntheticScene(angles, focal, imageSize, noise)
    %SYNTHETICSCENE Matched points of a rotating camera with known parameters.
    %
    % Syntax
    %   [cameras, imageSizes, keypoints, links] = syntheticScene(angles, focal, imageSize, noise)
    %
    % Inputs
    %   angles    - 1-by-N horizontal camera angles in degrees.
    %   focal     - Focal length in pixels.
    %   imageSize - [height width] of the images.
    %   noise     - Standard deviation of the point error in pixels.
    %
    % Outputs
    %   cameras    - 1-by-N struct array with the true f, cx, cy, K, R and isPlanar.
    %   imageSizes - N-by-3 array [height width channels].
    %   keypoints  - 1-by-N cell array of points [x y].
    %   links      - Struct array of image pairs (i, j, matches, H).

    arguments
        angles (1, :) double
        focal (1, 1) double {mustBePositive}
        imageSize (1, 2) double {mustBePositive}
        noise (1, 1) double {mustBeNonnegative} = 0
    end

    N = numel(angles);
    center = imageSize([2 1]) / 2;
    K = intrinsicMatrix(focal, center(1), center(2));
    cameras = repmat(struct('f', focal, 'cx', center(1), 'cy', center(2), 'K', K, ...
        'R', eye(3), 'isPlanar', false), 1, N);
    imageSizes = repmat([imageSize, 3], N, 1);

    % Points on a sphere around the camera
    azimuth = deg2rad(min(angles) - 40 + (max(angles) - min(angles) + 80) * rand(1, 400 * N));
    height = 0.8 * rand(1, 400 * N) - 0.4;
    rays = [sin(azimuth); height; cos(azimuth)];
    keypoints = cell(1, N); seen = zeros(N, size(rays, 2));

    for i = 1:N
        a = deg2rad(angles(i));
        cameras(i).R = [cos(a), 0, -sin(a); 0, 1, 0; sin(a), 0, cos(a)];
        p = K * cameras(i).R * rays;
        x = p(1:2, :) ./ p(3, :);
        visible = p(3, :) > 0 & all(x >= 1 & x <= imageSize([2 1])', 1);
        seen(i, visible) = 1:nnz(visible);
        keypoints{i} = x(:, visible)' + noise * randn(nnz(visible), 2);
    end

    links = struct('i', {}, 'j', {}, 'matches', {}, 'H', {});

    for i = 1:N - 1

        for j = i + 1:N
            both = seen(i, :) > 0 & seen(j, :) > 0;
            if nnz(both) < 20, continue, end
            links(end + 1) = struct('i', i, 'j', j, 'matches', [seen(i, both); seen(j, both)]', ...
                'H', K * cameras(i).R * cameras(j).R' / K); %#ok<AGROW>
        end

    end

end

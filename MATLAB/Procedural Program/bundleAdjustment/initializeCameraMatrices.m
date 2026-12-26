function cameras = initializeCameraMatrices(input, pairs, imageSizes, seed)
    %INITIALIZECAMERAMATRICES Starting cameras for the bundle adjustment.
    %
    % Syntax
    %   cameras = initializeCameraMatrices(input, pairs, imageSizes, seed)
    %
    % Description
    %   Estimates one focal length for all images from the pairwise homographies.
    %   Rotations and homographies are then chained from the seed image along the
    %   maximum spanning tree of the match counts, so each image is reached through
    %   its strongest links.
    %
    % Inputs
    %   input      - Settings struct (see inputs.m). Uses adjustment.focalMethod
    %                ('wConstraint' | 'shumSzeliskiOneHPaper') and
    %                adjustment.verboseInit (true: print rotation diagnostics).
    %   pairs      - 1-by-P struct array of linked image pairs with the fields
    %                i, j (image indices, i < j), Ui (matched points) and H (3-by-3
    %                homography, image j to image i).
    %   imageSizes - N-by-3 array of [height width channels].
    %   seed       - Index of the reference image.
    %
    % Outputs
    %   cameras - 1-by-N struct array with the fields:
    %               f        - focal length in pixels, the same for all images
    %               cx, cy   - principal point, the image center
    %               K        - 3-by-3 intrinsic matrix
    %               R        - 3-by-3 rotation (world to camera); identity for the seed
    %               H2seed   - 3-by-3 homography from the image to the seed image
    %               isPlanar - false.
    %
    % See also: bundleAdjustmentRKfFast

    arguments
        input (1, 1) struct
        pairs (1, :) struct
        imageSizes (:, 3) double {mustBeFinite}
        seed (1, 1) double {mustBeInteger, mustBePositive}
    end

    N = size(imageSizes, 1);

    switch input.adjustment.focalMethod
        case 'wConstraint'
            f = focalFromConstraints(pairs, imageSizes);
            label = 'Estimated focal length (robust)';
        case 'shumSzeliskiOneHPaper'
            f = focalFromHomographies(pairs, imageSizes);
            label = 'Estimated focal length Shum–Szeliski (single homography H)';
        otherwise
            error('Require one focal estimate method.')
    end

    if isnan(f)
        f = median(0.8 * max(imageSizes, [], 2));
        label = 'Cannot estimate the focal length from the image pairs. Using max(h,w) x 0.8 | f used';
    end

    fprintf('%s: %.4f pixels\n', label, f);

    cameras = repmat(struct('f', f, 'cx', 0, 'cy', 0, 'K', [], 'R', eye(3), 'H2seed', eye(3), 'isPlanar', false), 1, N);

    for i = 1:N
        cameras(i).cx = imageSizes(i, 2) / 2;
        cameras(i).cy = imageSizes(i, 1) / 2;
        cameras(i).K = intrinsicMatrix(f, cameras(i).cx, cameras(i).cy);
    end

    cameras = chainFromSeed(cameras, pairs, imageSizes, seed);
    if input.adjustment.verboseInit, printRotations(cameras, pairs, imageSizes); end
end

% ---------- Helper Functions ----------
function cameras = chainFromSeed(cameras, pairs, imageSizes, seed)
    %CHAINFROMSEED Chain rotations and homographies along the spanning tree.
    %
    % Syntax
    %   cameras = chainFromSeed(cameras, pairs, imageSizes, seed)
    %
    % Inputs
    %   cameras    - 1-by-N struct array with the field f.
    %   pairs      - Struct array of image pairs, see initializeCameraMatrices.
    %   imageSizes - N-by-3 array [height width channels].
    %   seed       - Index of the reference image.
    %
    % Outputs
    %   cameras - Cameras with the fields R and H2seed. Images that are not linked
    %             to the seed keep the identity.

    arguments
        cameras (1, :) struct
        pairs (1, :) struct
        imageSizes (:, 3) double
        seed (1, 1) double {mustBeInteger, mustBePositive}
    end

    N = numel(cameras);
    counts = accumarray([[pairs.i]', [pairs.j]'], arrayfun(@(p) size(p.Ui, 1), pairs)', [N, N]);
    tree = maximumSpanningTree(counts) > 0;
    visited = false(1, N);
    visited(seed) = true;
    queue = seed;

    while ~isempty(queue)
        i = queue(1); queue(1) = [];

        for j = find(tree(i, :) & ~visited)
            H = linkHomography(pairs, i, j); % image j to image i
            cameras(j).R = projectToSO3(relativeRotation(H, imageSizes(i, :), imageSizes(j, :), cameras(j).f)' * cameras(i).R);
            H = cameras(i).H2seed * H;
            cameras(j).H2seed = H / H(3, 3);
            visited(j) = true;
            queue(end + 1) = j; %#ok<AGROW>
        end

    end

end

function f = focalFromConstraints(pairs, imageSizes)
    %FOCALFROMCONSTRAINTS Focal length from the constraints on w = 1/f^2.
    %
    % Syntax
    %   f = focalFromConstraints(pairs, imageSizes)
    %
    % Inputs
    %   pairs      - Struct array of image pairs, see initializeCameraMatrices.
    %   imageSizes - N-by-3 array [height width channels].
    %
    % Outputs
    %   f - Median focal length in pixels, NaN if no pair gives one.

    arguments
        pairs (1, :) struct
        imageSizes (:, 3) double
    end

    ws = [];

    for pair = pairs
        H = normalizeDeterminant(centerHomography(pair.H, imageSizes(pair.i, :), imageSizes(pair.j, :)));
        if isempty(H), continue, end

        % Constraints with omega = diag(1/f^2, 1/f^2, 1)
        h1 = H(:, 1); h2 = H(:, 2);
        denominators = [h1(1) * h2(1) + h1(2) * h2(2), (h1(1) ^ 2 + h1(2) ^ 2) - (h2(1) ^ 2 + h2(2) ^ 2)];
        w = [-(h1(3) * h2(3)), h2(3) ^ 2 - h1(3) ^ 2] ./ denominators;
        ws = [ws, w(abs(denominators) > eps & isfinite(w) & w > 0)]; %#ok<AGROW>
    end

    % Remove outliers (median absolute deviation) and implausible values
    tolerance = 3 * mad(ws, 1);
    if tolerance == 0, tolerance = 1e-6 * max(1, median(ws)); end
    f = 1 ./ sqrt(ws(abs(ws - median(ws)) <= tolerance));
    longSide = median(max(imageSizes, [], 2));
    f = median(f(f >= 0.3 * longSide & f <= 6 * longSide));
end

function f = focalFromHomographies(pairs, imageSizes)
    %FOCALFROMHOMOGRAPHIES Focal length with the method of Shum and Szeliski.
    %
    % Syntax
    %   f = focalFromHomographies(pairs, imageSizes)
    %
    % Inputs
    %   pairs      - Struct array of image pairs, see initializeCameraMatrices.
    %   imageSizes - N-by-3 array [height width channels].
    %
    % Outputs
    %   f - Median over all pairs in both directions, NaN if no pair gives one.

    arguments
        pairs (1, :) struct
        imageSizes (:, 3) double
    end

    f = nan(numel(pairs), 2);

    for p = 1:numel(pairs)
        H = normalizeDeterminant(centerHomography(pairs(p).H, imageSizes(pairs(p).i, :), imageSizes(pairs(p).j, :)));
        if ~isempty(H), f(p, :) = [focalsHomographyShumsz(H), focalsHomographyShumsz(inv(H))]; end
    end

    f = median(f(isfinite(f) & f > 0 & f < 5e4)); % sanity cap
end

function tree = maximumSpanningTree(G)
    %MAXIMUMSPANNINGTREE Kruskal maximum spanning tree from match counts.
    %
    % Syntax
    %   tree = maximumSpanningTree(G)
    %
    % Description
    %   Returns an undirected graph adjacency
    %   matrix `tree` (N-by-N) representing the maximum spanning tree computed
    %   from the input weight matrix G. Higher weights are preferred.
    %
    % Inputs
    %   G    - N-by-N numeric weight matrix (e.g., match counts), symmetric or
    %          upper triangular.
    %
    % Outputs
    %   tree - N-by-N numeric adjacency matrix containing selected MST edges.

    arguments
        G (:, :) {mustBeNumeric, mustBeFinite}
    end

    n = size(G, 1);
    ccs = (1:n)';
    components = cell(n, 1);

    for i = 1:n
        components{i} = i;
    end

    tree = zeros(n);
    numEdges = 0;
    [values, indices] = sort(G(:), 'descend');

    for k = 1:length(indices)

        if values(k) > 0
            i = mod(indices(k) - 1, n) + 1;
            j = ceil(indices(k) / n);

            if ccs(i) ~= ccs(j)
                tree(i, j) = values(k);
                tree(j, i) = values(k);
                components{ccs(i)} = [components{ccs(i)}; components{ccs(j)}];
                ccs(components{ccs(j)}) = ccs(i);
                numEdges = numEdges + 1;
            end

        end

        if numEdges == n - 1
            break;
        end

    end

end

function printRotations(cameras, pairs, imageSizes)
    %PRINTROTATIONS Print the starting rotations and how well the pairs agree.
    %
    % Syntax
    %   printRotations(cameras, pairs, imageSizes)
    %
    % Inputs
    %   cameras    - 1-by-N struct array with the fields R and f.
    %   pairs      - Struct array of image pairs, see initializeCameraMatrices.
    %   imageSizes - N-by-3 array [height width channels].

    arguments
        cameras (1, :) struct
        pairs (1, :) struct
        imageSizes (:, 3) double
    end

    angleOf = @(R) acosd(max(-1, min(1, (trace(R) - 1) / 2)));

    errors = arrayfun(@(p) angleOf((cameras(p.i).R * cameras(p.j).R')' * ...
        relativeRotation(p.H, imageSizes(p.i, :), imageSizes(p.j, :), cameras(p.i).f)), pairs);
    fprintf('Init rotation consistency: mean=%.2f°, median=%.2f°, max=%.2f°\n', ...
        mean(errors), median(errors), max(errors));

    for i = 1:numel(cameras)
        fprintf('Cam %2d  |  det(R)=%.3f  |  angle=%7.2f°\n', i, det(cameras(i).R), angleOf(cameras(i).R));
    end

end

function R = relativeRotation(H, sizeI, sizeJ, f)
    %RELATIVEROTATION Rotation between two cameras from their homography.
    %
    % Syntax
    %   R = relativeRotation(H, sizeI, sizeJ, f)
    %
    % Inputs
    %   H            - 3-by-3 homography from image j to image i.
    %   sizeI, sizeJ - Image sizes [height width channels].
    %   f            - Focal length in pixels.
    %
    % Outputs
    %   R - 3-by-3 rotation, approximates R_i * R_j'.

    arguments
        H (3, 3) double
        sizeI (1, 3) double
        sizeJ (1, 3) double
        f (1, 1) double
    end

    Hc = centerHomography(H, sizeI, sizeJ);
    Hc = Hc / (sign(det(Hc)) * nthroot(abs(det(Hc)) + eps, 3));
    K = diag([f, f, 1]);
    R = projectToSO3(K \ Hc * K);
end

function H = normalizeDeterminant(H)
    %NORMALIZEDETERMINANT Scale a homography to determinant 1.
    %
    % Syntax
    %   H = normalizeDeterminant(H)
    %
    % Inputs
    %   H - 3-by-3 homography.
    %
    % Outputs
    %   H - Scaled homography, [] if it is degenerate.

    arguments
        H (3, 3) double
    end

    d = det(H);

    if isfinite(d) && d ~= 0
        H = H / (sign(d) * nthroot(abs(d), 3));
    else
        H = [];
    end

end

function f = focalsHomographyShumsz(H)
    %FOCALSHOMOGRAPHYSHUMSZ Estimate focal length from a single homography
    %
    % Syntax
    %   f = focalsHomographyShumsz(H)
    %
    % Description
    %   Computes an estimate of the focal length (in pixels) from a single
    %   3-by-3 homography matrix. The method follows Shum & Szeliski-style
    %   algebraic constraints and returns NaN when a valid estimate cannot be
    %   derived from the provided matrix.
    %
    % Inputs
    %   H  - 3-by-3 numeric homography matrix (may be unnormalized).
    %
    % Outputs
    %   f  - Scalar focal length estimate in pixels (double). Returns NaN
    %        if the estimate is invalid or cannot be computed.

    % Reference: Shum, HY., Szeliski, R. (2001). Construction of
    % Panoramic Image Mosaics with Global and Local Alignment.
    % In: Benosman, R., Kang, S.B. (eds) Panoramic Vision.
    % Monographs in Computer Science. Springer, New York,
    % NY. https://doi.org/10.1007/978-1-4757-3482-9_13

    arguments
        H (3, 3) double {mustBeFinite}
    end

    if isempty(H)
        f = NaN; return;
    end

    % --- f1 ---
    d1 = H(3, 1) * H(3, 2);
    d2 = (H(3, 2) - H(3, 1)) * (H(3, 2) + H(3, 1));
    v1 =- (H(1, 1) * H(1, 2) + H(2, 1) * H(2, 2)) / d1;
    v2 = (H(1, 1) ^ 2 + H(2, 1) ^ 2 - H(1, 2) ^ 2 - H(2, 2) ^ 2) / d2;

    if v1 < v2
        tmp = v1; v1 = v2; v2 = tmp;
    end

    if v1 > 0 && v2 > 0
        f1 = sqrt(v1 * (abs(d1) > abs(d2)) + v2 * (abs(d1) <= abs(d2)));
    elseif v1 > 0
        f1 = sqrt(v1);
    else
        f = NaN; return;
    end

    % --- f0 ---
    d1 = H(1, 1) * H(2, 1) + H(1, 2) * H(2, 2);
    d2 = H(1, 1) ^ 2 + H(1, 2) ^ 2 - H(2, 1) ^ 2 - H(2, 2) ^ 2;
    v1 = -H(1, 3) * H(2, 3) / d1;
    v2 = (H(2, 3) ^ 2 - H(1, 3) ^ 2) / d2;

    if v1 < v2
        tmp = v1; v1 = v2; v2 = tmp;
    end

    if v1 > 0 && v2 > 0
        f0 = sqrt(v1 * (abs(d1) > abs(d2)) + v2 * (abs(d1) <= abs(d2)));
    elseif v1 > 0
        f0 = sqrt(v1);
    else
        f = NaN; return;
    end

    f = sqrt(f1 * f0); % geometric mean
end

function [cameras, seed] = bundleAdjustmentRKfFast(input, links, keypoints, imageSizes, opts)
    % BUNDLEADJUSTMENTRKFFAST Brown-Lowe (IJCV 2007, Sec. 4) bundle adjustment, fast.
    %   [cameras, seed] = bundleAdjustmentRKfFast(input, links, keypoints, imageSizes)
    %   [cameras, seed] = bundleAdjustmentRKfFast(..., Name = Value)
    %
    %   Refines the cameras of one panorama. initializeCameraMatrices gives the
    %   starting cameras, and flat scenes are adjusted with
    %   bundleAdjustmentHFast. The optimiser follows the paper and runs fast:
    %
    %   - 4 parameters per camera [theta_x theta_y theta_z f]; seed keeps R
    %     fixed (gauge) and only optimises f.
    %   - Residual (Eq. 14-15): r = u_i - K_i R_i R_j' K_j^-1 u_j, both
    %     directions (unless 'OneDirection').
    %   - Huber robust cost (Eq. 16) with sigma = 'SigmaHuber'; IRLS weights.
    %   - LM update (Eq. 18): (J'WJ + lambda*Cp^-1) dPhi = -J'Wr, with the
    %     paper's prior Cp: sigma_theta = pi/16, sigma_f = fbar/10.
    %   - Rotation update R <- expm([dtheta]x) * R, and Jacobians that match
    %     that update for BOTH cameras of a pair.
    %   - Images added one at a time in best-match order, initialised from
    %     the matches to the images already added, global LM after each
    %     addition.
    %
    %   'PaperExact' (false, default). When true, follows the paper's own
    %   choices (on 12 test datasets it failed on wide / 360-degree
    %   panoramas, e.g. 3419 px RMSE vs 1.22 px, so it is off by default):
    %     1. Rotation parameterised by absolute theta, R = expm([theta]x),
    %        additive update theta <- theta + dtheta, and the paper's
    %        derivative dR/dtheta_m = R [e_m]x (Eq. 20-22).
    %     2. A new image starts with the SAME rotation and focal length as
    %        the image it best matches.
    %     3. Huber sigma = Inf (plain least squares) while images are being
    %        added; sigma = 'SigmaHuber' for the final solution.
    %     4. No gauge fixing: every camera, the seed included, has 4 free
    %        parameters (the prior damping lambda*Cp^-1 regularises the
    %        global rotation). At the end the rotations are re-expressed
    %        relative to the seed (R_i <- R_i R_seed'), which leaves every
    %        residual unchanged and keeps the output frame as before.
    %   'PaperExact' false uses the earlier variant: left-multiplicative
    %   update R <- expm([dtheta]x) R with its exact Jacobian, new images
    %   initialised from the rays matched to all images already added,
    %   sigma = 'SigmaHuber' throughout, and the seed rotation fixed.
    %   Not from the paper either way: IRLS weights for Huber, the lambda
    %   schedule (x10 / /10), stopping tolerances, iteration caps,
    %   'MaxMatches' subsampling (Inf = all RANSAC inliers, as in the paper)
    %   and 'CameraMotion'.
    %
    %   Speed comes from: residuals and Jacobians of ALL matches of ALL pairs
    %   computed in one vectorised pass (no per-match or per-pair function
    %   calls, only size/class argument checks in the inner loop), cost-only
    %   evaluation of trial steps, a 4N x 4N normal matrix solved by
    %   Cholesky, no parfor overhead, and a short LM run per added image with
    %   a full run at the end.
    %
    %   Name-value options (default):
    %     SigmaHuber (input.adjustment.huberSigma): Huber sigma in pixels.
    %     MaxLMIters (input.adjustment.maxIterations): LM iterations of the
    %                         final global pass.
    %     Lambda0 (input.adjustment.lambda): initial LM damping.
    %     MaxMatches (input.adjustment.maxMatches): largest number of matches
    %                         per image pair.
    %     OneDirection (input.adjustment.oneDirection): true measures
    %                         residuals in image i only.
    %     Verbose (input.adjustment.verbose): false prints only the final result.
    %     CameraMotion (input.panorama.cameraMotion): how the camera moved.
    %       'auto'              - rotation model, but detect a camera
    %                             TRANSLATING over a flat scene (the focal
    %                             length runs away) and switch to the flat
    %                             motion with the lowest BIC (chooseFlatModel)
    %       'rotating'          - rotation model, never switch
    %       'planar'            - flat scene: shift, rotation and scale
    %       'planarSkew'        - flat scene: affine
    %       'planarPerspective' - flat scene: homography
    %       'translation'       - flat scene: shift only
    %                         Flat scenes use bundleAdjustmentHFast, which sets
    %                         cameras(:).isPlanar = true and .H2refined
    %                         (renderPanorama then uses the planar path).
    %     UserSeed ([]): index of the reference image, [] = the image with
    %                         the most matches.
    %     PriorSigmaF ([]): prior sigma of f in pixels, [] = fbar/10 as in
    %                         the paper.
    %     PaperExact (false): see above.
    %     FunctionTolerance (1e-3): stop when relative cost drop is below.
    %     MaxLMItersPerStep (10): LM iterations after each added image;
    %                         the final global pass uses MaxLMIters.
    %     PlanarFocalRatio (4) and PlanarMaxSpanDeg (60): planar when
    %                         f / image size > 4 (per-image FOV < ~14 deg) and
    %                         the panorama spans < 60 deg. Switches early
    %                         (mid-run) only if f has also doubled.
    %
    % Inputs
    %   input      - settings struct (see inputs.m); uses adjustment and
    %                panorama.cameraMotion
    %   links      - struct array of matched image pairs with the fields i, j
    %                (i < j), matches (Mx2 [index_i index_j]) and H (3x3
    %                homography, image j to image i)
    %   keypoints  - cell array of N keypoint arrays, rows [x y]
    %   imageSizes - Nx3 array [height width channels]
    %
    % Outputs
    %   cameras - 1xN struct array with fields f, cx, cy, K, R, isPlanar and
    %             H2seed, and for planar panoramas H2refined and flatMotion, the
    %             name of the fitted flat motion
    %   seed    - index of the reference image
    %
    % See also initializeCameraMatrices, bundleAdjustmentHFast

    arguments
        input (1, 1) struct
        links (1, :) struct
        keypoints cell {mustBeVector}
        imageSizes (:, 3) double {mustBeFinite}
        opts.SigmaHuber (1, 1) double {mustBePositive} = input.adjustment.huberSigma
        opts.MaxLMIters (1, 1) double {mustBePositive} = input.adjustment.maxIterations
        opts.Lambda0 (1, 1) double {mustBePositive} = input.adjustment.lambda
        opts.MaxMatches (1, 1) double {mustBePositive} = input.adjustment.maxMatches
        opts.OneDirection (1, 1) logical = input.adjustment.oneDirection
        opts.Verbose (1, 1) logical = input.adjustment.verbose
        opts.CameraMotion {mustBeMember(opts.CameraMotion, {'auto', 'rotating', 'planar', ...
            'planarSkew', 'planarPerspective', 'translation'})} = input.panorama.cameraMotion
        opts.UserSeed double {mustBeScalarOrEmpty, mustBeInteger, mustBePositive} = []
        opts.PriorSigmaF double {mustBeScalarOrEmpty, mustBePositive} = []
        opts.PaperExact (1, 1) logical = false
        opts.FunctionTolerance (1, 1) double {mustBePositive} = 1e-3
        opts.MaxLMItersPerStep (1, 1) double {mustBePositive} = 10
        opts.PlanarFocalRatio (1, 1) double {mustBePositive} = 4     % f / image size (FOV < ~14 deg)
        opts.PlanarMaxSpanDeg (1, 1) double {mustBePositive} = 60    % total panorama span
    end

    N = numel(keypoints);

    % Matched points of every pair, and the match counts between all images
    pairs = struct('i', {links.i}, 'j', {links.j}, 'H', {links.H}, ...
        'Ui', arrayfun(@(l) keypoints{l.i}(l.matches(:, 1), :), links, 'UniformOutput', false), ...
        'Uj', arrayfun(@(l) keypoints{l.j}(l.matches(:, 2), :), links, 'UniformOutput', false));
    counts = accumarray([[pairs.i, pairs.j]; [pairs.j, pairs.i]]', ...
        repmat(arrayfun(@(p) size(p.Ui, 1), pairs), 1, 2)', [N, N]);

    % ------------------ Seed ------------------
    seed = opts.UserSeed;
    if isempty(seed), [~, seed] = max(sum(counts, 1)); end

    if seed > N
        error('bundleAdjustmentRKfFast:SeedIndex', 'UserSeed must be in [1..N].');
    end

    if opts.Verbose
        fprintf('\n=== Camera Initialization ===\n');
        fprintf('Seed image: %d (best connected)\n', seed);
        fprintf('Using focal estimation method: %s\n', input.adjustment.focalMethod);
    end

    % ------------------ Flat scene chosen by the user ------------------
    if ~ismember(opts.CameraMotion, {'auto', 'rotating'})
        cameras = adjustFlatScene(input, pairs, imageSizes, seed, opts);
        return
    end

    cameras = initializeCameraMatrices(input, pairs, imageSizes, seed);
    f0 = cameras(seed).f;           % initial focal estimate (for drift detection)
    detectPlanar = strcmp(opts.CameraMotion, 'auto');

    % ------------------ Edges for BA: 2xM point arrays, capped once ------------------
    edges = buildEdges(pairs, opts.MaxMatches);

    initialized = false(N, 1);
    initialized(seed) = true;
    banned = false(N, N);

    if opts.Verbose
        fprintf('\n=== Incremental Bundle Adjustment (Brown-Lowe, fast) ===\n');
        fprintf('Step 1/%d: Initialized seed camera %d (f=%.1f px)\n', N, seed, cameras(seed).f);
    end

    step = 1;
    while step < N
        % Best uninitialised image = strongest single link to the initialised set
        score = counts .* double(~initialized) .* double(initialized.');
        score(banned) = 0;
        [bestScore, lin] = max(score(:));
        if bestScore <= 0
            if opts.Verbose
                fprintf('Warning: No more images with matches to add (added %d/%d)\n', step, N);
            end
            break
        end
        [bestImage, bestMatchTo] = ind2sub([N, N], lin);

        % Need >= 4 matches on that edge
        e = findEdge(edges, bestImage, bestMatchTo);
        if isempty(e) || size(edges(e).Ui, 2) < 4
            banned(bestImage, bestMatchTo) = true;   % try the next best link
            continue
        end

        cameras(bestImage) = addCamera(cameras, bestImage, bestMatchTo, find(initialized), pairs, edges, opts);
        initialized(bestImage) = true;
        step = step + 1;

        sigStep = opts.SigmaHuber;
        if opts.PaperExact, sigStep = Inf; end   % paper: sigma = Inf during initialisation
        [cameras, rmse, nIt] = runLM(cameras, find(initialized), seed, edges, opts, ...
            min(opts.MaxLMItersPerStep, opts.MaxLMIters), sigStep);

        if opts.Verbose
            fprintf('Step %d/%d: Added camera %d (best match to %d: %d pairs)  RMSE %.3f px, %d LM iters\n', ...
                step, N, bestImage, bestMatchTo, bestScore, rmse, nIt);
        end

        % Early switch: focal drifting up = translating camera over a flat scene
        if detectPlanar && step >= 3
            [isPlanar, fr, span] = looksPlanar(cameras, find(initialized), imageSizes, opts);
            f = median([cameras(initialized).f]);

            if isPlanar && f > 2 * f0
                fprintf('Early switch to PLANAR (translating camera): f grew %.0f -> %.0f px, f/size = %.1f (per-image FOV %.1f deg), span %.1f deg.\n', ...
                    f0, f, fr, 2 * atand(0.5 / fr), span);
                [cameras, isFlat] = tryFlatModel(cameras, input, pairs, imageSizes, seed, opts);
                if isFlat, return, end
                detectPlanar = false;
            end
        end
    end

    % ------------------ Final global pass ------------------
    camList = find(initialized);
    if isscalar(camList), return, end

    [cameras, rmse, nIt] = runLM(cameras, camList, seed, edges, opts, opts.MaxLMIters, opts.SigmaHuber);
    if opts.PaperExact, cameras = anchorToSeed(cameras, camList, seed); end

    fprintf('Final bundle adjustment RMSE: %.3f pixels (%d LM iters)\n', rmse, nIt);
    focals = [cameras(camList).f];
    fprintf('Focal lengths: mean=%.1f px, std=%.1f px, range=[%.1f, %.1f]\n', ...
        mean(focals), std(focals), min(focals), max(focals));

    % Final check: tiny per-image FOV and small total span -> planar model
    if detectPlanar
        [isPlanar, fr, span] = looksPlanar(cameras, camList, imageSizes, opts);
        if isPlanar
            fprintf('Final solution looks planar (translating camera): f/size = %.1f (per-image FOV %.1f deg), span %.1f deg.\n', ...
                fr, 2 * atand(0.5 / fr), span);
            cameras = tryFlatModel(cameras, input, pairs, imageSizes, seed, opts);
        end
    end
end

function camera = addCamera(cameras, k, bestMatch, initialized, pairs, edges, opts)
    % ADDCAMERA Starting rotation and focal length of the next camera.
    %   camera = addCamera(cameras, k, bestMatch, initialized, pairs, edges, opts)
    %   The rotation fits the matched rays (Kabsch / Wahba) of ALL edges to
    %   already initialised images, not only of the best one:
    %   - Projecting K^-1 H K onto SO(3) fails when H is not close to a
    %     rotation (translating camera): the new camera then starts ~one
    %     image shift off and the first LM step can collapse f.
    %   - At a 360 deg loop closure the new image links both ends of the open
    %     chain, which disagree (f drifts while the loop is open). Starting
    %     from one end only can put matched points behind the camera and LM
    %     then collapses f; using every edge splits the disagreement between
    %     both ends.
    %
    % Inputs
    %   cameras     - 1xN struct array
    %   k           - index of the camera to add
    %   bestMatch   - initialised image with the most matches to it
    %   initialized - indices of the initialised cameras
    %   pairs       - struct array of image pairs with the field H
    %   edges       - struct array of matched points from buildEdges
    %   opts        - options struct (PaperExact: use the rotation of the best match)
    %
    % Outputs
    %   camera - camera k with new R, f and K

    arguments
        cameras (1, :) struct
        k (1, 1) double {mustBeInteger, mustBePositive}
        bestMatch (1, 1) double {mustBeInteger, mustBePositive}
        initialized (1, :) double {mustBeInteger, mustBePositive}
        pairs (1, :) struct
        edges (1, :) struct
        opts (1, 1) struct
    end

    camera = cameras(k);
    best = cameras(bestMatch);
    R = [];
    if opts.PaperExact, R = best.R; end          % paper: same rotation as the best match

    % The new camera's rays use its own initial f here; f is copied from the
    % best match only afterwards. Copying it first changes how far f drifts on
    % translating scans, which the planar detection relies on.
    if isempty(R), R = rotationFromRaysMulti(edges, k, initialized, cameras); end

    if isempty(R)
        R = best.R;
        H = camera.K \ linkHomography(pairs, k, bestMatch) * best.K;
        if all(isfinite(H(:))), R = projectToSO3(H) * best.R; end
    end

    camera.R = R;
    camera.f = best.f;
    camera.K = intrinsicMatrix(camera.f, camera.cx, camera.cy);
end

%==========================================================================
% Rotation vs planar (translating camera) model selection
%==========================================================================
function [cameras, isFlat] = tryFlatModel(cameras, input, pairs, imageSizes, seed, opts)
    % TRYFLATMODEL Replace the rotation model by a flat one, if that is sane.
    %   [cameras, isFlat] = tryFlatModel(cameras, input, pairs, imageSizes, seed, opts)
    %
    % Inputs
    %   cameras    - 1xN struct array of the rotation model
    %   input      - settings struct
    %   pairs      - struct array of image pairs (i, j, H, Ui, Uj)
    %   imageSizes - Nx3 array [height width channels]
    %   seed       - index of the reference image
    %   opts       - bundleAdjustmentRKfFast options
    %
    % Outputs
    %   cameras - cameras of the flat model, or the input if it is degenerate
    %   isFlat  - true if the flat model is used

    arguments
        cameras (1, :) struct
        input (1, 1) struct
        pairs (1, :) struct
        imageSizes (:, 3) double {mustBeFinite}
        seed (1, 1) double {mustBeInteger, mustBePositive}
        opts (1, 1) struct
    end

    flat = chooseFlatModel(input, pairs, imageSizes, seed, opts);
    isFlat = planarSolutionSane(flat, imageSizes);

    if isFlat
        cameras = flat;
    else
        fprintf('Keeping the rotation model.\n');
    end
end

function [isPlanar, fr, span] = looksPlanar(cameras, camList, imageSizes, opts)
    % LOOKSPLANAR Decide between the rotation and the planar (translating) model.
    %   [isPlanar, fr, span] = looksPlanar(cameras, camList, imageSizes, opts)
    %   A camera translating over a flat scene drives the rotation model's
    %   focal length up (f -> inf makes rotations look like translations).
    %   Planar when the per-image field of view is tiny (f / image size above
    %   PlanarFocalRatio) AND the whole panorama spans a small angle
    %   (PlanarMaxSpanDeg), so a flat canvas is valid either way.
    %
    % Inputs
    %   cameras    - 1xN struct array with fields f and R
    %   camList    - indices of the initialised cameras
    %   imageSizes - NxM array, rows [height width ...]
    %   opts       - options struct (PlanarFocalRatio, PlanarMaxSpanDeg)
    %
    % Outputs
    %   isPlanar - true when the solution looks planar
    %   fr       - median focal length / median image size
    %   span     - largest angle between two optical axes (degrees)

    arguments
        cameras (1, :) struct
        camList (1, :) double {mustBeInteger, mustBePositive}
        imageSizes (:, :) double {mustBeFinite}
        opts (1, 1) struct
    end

    camList = camList(:).';
    fr = median([cameras(camList).f]) / median(max(imageSizes(camList, 1:2), [], 2));
    ax = zeros(3, numel(camList));
    for k = 1:numel(camList)
        ax(:, k) = cameras(camList(k)).R.' * [0; 0; 1];   % optical axes
    end
    span = max(max(acosd(min(max(ax.' * ax, -1), 1))));
    isPlanar = fr > opts.PlanarFocalRatio && span < opts.PlanarMaxSpanDeg;
end

function ok = planarSolutionSane(cameras, imageSizes)
    % PLANARSOLUTIONSANE Check that a planar solution is not degenerate.
    %   ok = planarSolutionSane(cameras, imageSizes)
    %   Reject a planar (homography) solution that maps any image to a
    %   degenerate shape on the canvas: corners on both sides of the horizon
    %   (w changes sign), a self-crossing or non-convex outline, or an area
    %   far from the image's own area (shrunk below 1/5 or grown above 5x).
    %   This happens when a weak pairwise homography (few matches in a small
    %   overlap) is the only link between two groups of images: the 8-DOF
    %   planar model reproduces its false scale/perspective exactly and passes
    %   it on to every image behind it, while the rotation model cannot.
    %
    % Inputs
    %   cameras    - 1xN struct array with field H2refined (3x3, image to
    %                canvas). Empty or non-finite entries count as degenerate.
    %   imageSizes - NxM array, rows [height width ...]
    %
    % Outputs
    %   ok - true when every image maps to a plausible shape

    arguments
        cameras (1, :) struct
        imageSizes (:, :) double {mustBeFinite}
    end

    ok = true; bad = [];
    for k = 1:numel(cameras)
        H = cameras(k).H2refined;
        if isempty(H) || ~all(isfinite(H(:))), bad(end+1) = k; continue; end %#ok<AGROW>
        h = imageSizes(k, 1); w = imageSizes(k, 2);
        C = H * [1 w w 1; 1 1 h h; 1 1 1 1];
        if any(sign(C(3, :)) ~= sign(C(3, 1))) || any(C(3, :) == 0)
            bad(end+1) = k; continue; %#ok<AGROW>
        end
        X = C(1:2, :) ./ C(3, :);
        E = circshift(X, -1, 2) - X;                        % edge vectors
        cr = E(1, :) .* circshift(E(2, :), -1) - E(2, :) .* circshift(E(1, :), -1);
        areaRatio = polyarea(X(1, :), X(2, :)) / (h * w);
        if ~(all(cr > 0) || all(cr < 0)) || areaRatio < 0.2 || areaRatio > 5
            bad(end+1) = k; %#ok<AGROW>
        end
    end
    if ~isempty(bad)
        ok = false;
        fprintf(['Planar solution rejected: degenerate homographies for image(s) %s ', ...
            '(weak link between image groups, or not a flat scene).\n'], mat2str(bad));
    end
end

function cameras = adjustFlatScene(input, pairs, imageSizes, seed, opts)
    % ADJUSTFLATSCENE Bundle adjustment with the flat motion the user chose.
    %   cameras = adjustFlatScene(input, pairs, imageSizes, seed, opts)
    %   If the result is degenerate, the next simpler model is tried:
    %   projective, affine, similarity. The simplest one is kept in any case.
    %
    % Inputs
    %   input      - settings struct
    %   pairs      - struct array of image pairs (i, j, H, Ui, Uj)
    %   imageSizes - Nx3 array [height width channels]
    %   seed       - index of the reference image
    %   opts       - bundleAdjustmentRKfFast options
    %
    % Outputs
    %   cameras - 1xN struct array with H2refined set and isPlanar = true

    arguments
        input (1, 1) struct
        pairs (1, :) struct
        imageSizes (:, 3) double {mustBeFinite}
        seed (1, 1) double {mustBeInteger, mustBePositive}
        opts (1, 1) struct
    end

    switch opts.CameraMotion
        case 'planarPerspective', models = {'projective', 'affine', 'similarity'};
        case 'planarSkew', models = {'affine', 'similarity'};
        case 'planar', models = {'similarity'};
        case 'translation', models = {'translation'};
    end

    for k = 1:numel(models)
        [cameras, info] = switchToPlanar(input, pairs, imageSizes, seed, opts, models{k});
        fprintf('Flat scene bundle adjustment (%s): RMSE %.3f pixels (%d LM iters)\n', ...
            models{k}, info.rmse, info.iters);

        if planarSolutionSane(cameras, imageSizes), return, end

        if k < numel(models)
            fprintf('Trying the simpler %s model.\n', models{k + 1});
        end

    end

    warning('bundleAdjustmentRKfFast:FlatScene', ...
        'The images do not fit the camera motion ''%s'' well. The panorama may be distorted.', opts.CameraMotion);
end

function cameras = chooseFlatModel(input, pairs, imageSizes, seed, opts)
    % CHOOSEFLATMODEL Fit the four flat motions and keep the best one by BIC.
    %   cameras = chooseFlatModel(input, pairs, imageSizes, seed, opts)
    %   A homography always fits best, but on scans without perspective its
    %   extra parameters only fit noise and make the images drift in size. The
    %   Bayesian information criterion charges log(n) for every parameter:
    %       BIC = cost / sigma^2 + p * (images - 1) * log(n)
    %   cost is the Huber cost over the same n residuals for all models, and p
    %   the parameters per image. All models share one noise level sigma: the
    %   error of the homography, but at least 0.5 px. Differences below 10 are
    %   no clear evidence, so the simplest model within 10 of the lowest BIC
    %   is kept.
    %
    % Inputs
    %   input      - settings struct
    %   pairs      - struct array of image pairs (i, j, H, Ui, Uj)
    %   imageSizes - Nx3 array [height width channels]
    %   seed       - index of the reference image
    %   opts       - bundleAdjustmentRKfFast options
    %
    % Outputs
    %   cameras - 1xN struct array with H2refined set and isPlanar = true

    arguments
        input (1, 1) struct
        pairs (1, :) struct
        imageSizes (:, 3) double {mustBeFinite}
        seed (1, 1) double {mustBeInteger, mustBePositive}
        opts (1, 1) struct
    end

    models = {'translation', 'similarity', 'affine', 'projective'};     % simplest first
    numParams = [2, 4, 6, 8];                                           % per image
    minSigma = 0.5;                                                     % keypoint noise in pixels
    minDifference = 10;                                                 % smaller BIC differences are ties

    candidates = cell(1, 4);
    cost = zeros(1, 4);
    for k = 1:4
        [candidates{k}, info] = switchToPlanar(input, pairs, imageSizes, seed, opts, models{k});
        cost(k) = info.cost;
    end

    n = 2 * info.numResiduals;                  % x and y of every measured point
    sigma = max(minSigma, sqrt(cost(4) / n));
    bic = cost / sigma ^ 2 + numParams * (numel(info.order) - 1) * log(n);
    best = find(bic - min(bic) < minDifference, 1);
    if isempty(best), best = 4; end             % no usable score: homography
    cameras = candidates{best};

    fprintf('Flat motion chosen by BIC: %s (above the lowest BIC: %s).\n', cameras(1).flatMotion, ...
        strjoin(compose('%s %.0f', string(models(:)), bic(:) - min(bic)), ', '));
end

function [cameras, info] = switchToPlanar(input, pairs, imageSizes, seed, opts, model)
    % SWITCHTOPLANAR Run bundle adjustment with a flat-scene model.
    %   [cameras, info] = switchToPlanar(input, pairs, imageSizes, seed, opts, model)
    %   Re-initialises the cameras and refines the transforms of the images to
    %   the canvas with bundleAdjustmentHFast.
    %
    % Inputs
    %   input      - settings struct
    %   pairs      - struct array of image pairs (i, j, H, Ui, Uj)
    %   imageSizes - Nx3 array [height width channels]
    %   seed       - index of the reference image
    %   opts       - bundleAdjustmentRKfFast options
    %   model      - 'projective' | 'affine' | 'similarity' | 'translation'
    %
    % Outputs
    %   cameras - 1xN struct array with H2refined and flatMotion set and
    %             isPlanar = true
    %   info    - statistics from bundleAdjustmentHFast

    arguments
        input (1, 1) struct
        pairs (1, :) struct
        imageSizes (:, 3) double {mustBeFinite}
        seed (1, 1) double {mustBeInteger, mustBePositive}
        opts (1, 1) struct
        model (1, :) char
    end

    cameras = initializeCameraMatrices(input, pairs, imageSizes, seed);
    [H2refined, info] = bundleAdjustmentHFast(pairs, imageSizes, seed, {cameras.H2seed}, ...
        Model = model, MaxIters = opts.MaxLMIters, Huber = opts.SigmaHuber, ...
        MaxMatches = opts.MaxMatches, Verbose = opts.Verbose);
    [cameras.H2refined] = H2refined{:};
    [cameras.isPlanar] = deal(true);          % renderPanorama uses the planar path

    switch model                              % same names as input.panorama.cameraMotion
        case 'projective', flatMotion = 'planarPerspective';
        case 'affine', flatMotion = 'planarSkew';
        case 'similarity', flatMotion = 'planar';
        case 'translation', flatMotion = 'translation';
    end

    [cameras.flatMotion] = deal(flatMotion);
end

%==========================================================================
% Levenberg-Marquardt (Brown-Lowe Eq. 18), fully vectorised over all matches
%==========================================================================
function [cameras, rmse, it] = runLM(cameras, camList, seed, edges, opts, maxIters, sigHuber)
    % RUNLM Levenberg-Marquardt minimisation of the robust reprojection error.
    %   [cameras, rmse, it] = runLM(cameras, camList, seed, edges, opts, ...
    %       maxIters, sigHuber) refines R and f of the cameras in camList with
    %   the damped normal equations of Brown-Lowe Eq. 18.
    %
    % Inputs
    %   cameras  - 1xN struct array with fields R, f, K, cx, cy
    %   camList  - indices of the cameras to optimise
    %   seed     - index of the gauge camera (R fixed unless PaperExact)
    %   edges    - struct array of matched points from buildEdges
    %   opts     - options struct (PaperExact, PriorSigmaF, OneDirection,
    %              Lambda0, FunctionTolerance)
    %   maxIters - maximum number of LM iterations
    %   sigHuber - Huber sigma in pixels (Inf = plain least squares)
    %
    % Outputs
    %   cameras - refined cameras
    %   rmse    - root mean square residual per coordinate (pixels) of the
    %             accepted solution
    %   it      - number of LM iterations run

    arguments
        cameras (1, :) struct
        camList (1, :) double {mustBeInteger, mustBePositive}
        seed (1, 1) double {mustBeInteger, mustBePositive}
        edges (1, :) struct
        opts (1, 1) struct
        maxIters (1, 1) double {mustBePositive}
        sigHuber (1, 1) double {mustBePositive}
    end

    camList = camList(:).';
    N = numel(cameras);
    act = false(1, N); act(camList) = true;
    E = edges(act([edges.i]) & act([edges.j]));
    rmse = 0; it = 0;
    if isempty(E), return; end

    % Parameter layout: pidx(c,:) = columns of [tx ty tz f] in the state
    % vector, 0 = not optimised. Seed keeps R fixed (only f free), except
    % with PaperExact (no gauge fixing).
    paper = opts.PaperExact;
    pidx = zeros(N, 4); P = 0;
    for c = camList
        if c == seed && ~paper
            pidx(c, 4) = P + 1; P = P + 1;
        else
            pidx(c, :) = P + (1:4); P = P + 4;
        end
    end

    % Paper prior C_p: sigma_theta = pi/16, sigma_f = fbar/10, used as LM damping
    fbar = mean([cameras(camList).f]);
    sigF = opts.PriorSigmaF;
    if isempty(sigF), sigF = fbar / 10; end
    D = zeros(P, 1);
    rotCols = pidx(camList, 1:3); rotCols = rotCols(rotCols > 0);
    D(rotCols) = 1 / (pi/16)^2;
    D(pidx(camList, 4)) = 1 / sigF^2;

    prep = prepareResiduals(E, opts.OneDirection);

    lambda = opts.Lambda0;
    [cost, H, g, rmse, nBehind] = evaluateAll(cameras, prep, pidx, P, sigHuber, true, paper);
    for it = 1:maxIters
        A = H + lambda * diag(D);
        [Rc, flag] = chol(A);
        if flag ~= 0                       % not positive definite: damp more
            lambda = lambda * 10;
            if lambda > 1e12, break; end
            continue
        end
        delta = -(Rc \ (Rc.' \ g));

        camT = applyDelta(cameras, delta, camList, pidx, paper);

        % Trust region on focal length: a step that changes any f by more
        % than 2x (e.g. an undamped Gauss-Newton jump to the f = 1 floor) is
        % treated as a failed step, so lambda grows and the step shrinks.
        % Without this a single such step can be accepted (the Huber cost
        % drops) and BA ends in the degenerate f -> 1 px solution.
        fRatio = [camT(camList).f] ./ [cameras(camList).f];
        if any(fRatio > 2 | fRatio < 0.5)
            lambda = lambda * 10;
            if lambda > 1e12, break; end
            continue
        end

        [costT, ~, ~, ~, nBehindT] = evaluateAll(camT, prep, pidx, P, sigHuber, false, paper);

        % Cheirality: a step that puts more matched points behind a camera
        % is rejected. Their projections are meaningless (the residual
        % formula flips them through the image center), so a Huber cost
        % drop there can lead LM into the degenerate small-f solution.
        if costT < cost && nBehindT <= nBehind
            rel = (cost - costT) / max(cost, eps);
            cameras = camT;
            lambda = max(lambda / 10, 1e-12);
            [cost, H, g, rmse, nBehind] = evaluateAll(cameras, prep, pidx, P, sigHuber, true, paper);
            if rel < opts.FunctionTolerance, break; end
        else
            lambda = lambda * 10;
            if lambda > 1e12, break; end
        end
    end
end

function cams = applyDelta(cams, delta, camList, pidx, paper)
    % APPLYDELTA Apply one LM step to the camera parameters.
    %   cams = applyDelta(cams, delta, camList, pidx, paper)
    %   delta is deliberately not required to be finite: runLM rejects a bad
    %   trial step through its cost instead of stopping with an error.
    %
    % Inputs
    %   cams    - 1xN struct array with fields R, f, K, cx, cy
    %   delta   - Px1 parameter step
    %   camList - indices of the cameras to update
    %   pidx    - Nx4 map to state columns [tx ty tz f] (0 = not optimised)
    %   paper   - true: additive update of the absolute rotation vector;
    %             false: left-multiplicative update R <- expm([dtheta]x) R
    %
    % Outputs
    %   cams - updated cameras (f is kept >= 1 pixel)

    arguments
        cams (1, :) struct
        delta (:, 1) double
        camList (1, :) double {mustBeInteger, mustBePositive}
        pidx (:, 4) double
        paper (1, 1) logical
    end

    for c = camList
        if pidx(c, 1) > 0
            d = delta(pidx(c, 1:3));
            if paper
                % paper: absolute theta, R = expm([theta]x), theta <- theta + dtheta
                cams(c).R = expSO3(logSO3(cams(c).R) + d);
            else
                % left-multiplicative: R <- expm([dtheta]x) R
                cams(c).R = expSO3(d) * cams(c).R;
            end
        end
        f = max(cams(c).f + delta(pidx(c, 4)), 1);
        cams(c).f = f;
        cams(c).K = intrinsicMatrix(f, cams(c).cx, cams(c).cy);
    end
end

function prep = prepareResiduals(E, oneDirection)
    % PREPARERESIDUALS Matched points of every pair and direction.
    %   prep = prepareResiduals(E, oneDirection)
    %
    % Inputs
    %   E            - struct array of edges with fields i, j, Ui, Uj (2xM)
    %   oneDirection - true: residuals in image i only; false: both images
    %
    % Outputs
    %   prep - struct with fields
    %            o, s    observing / source camera of each direction
    %            count   number of matches over all directions
    %            blocks  struct array of matches in groups of about blockSize: dirs
    %                    (directions), at (index into dirs), UO and US (observed and
    %                    source points, rows [x y]), G (matrix that sums per direction)
    %            p, q, full  index maps of the products of the derivatives

    arguments
        E (1, :) struct
        oneDirection (1, 1) logical
    end

    blockSize = 1500;                       % matches
    prep.o = [E.i]; prep.s = [E.j];         % error measured in image i
    UO = {E.Ui}; US = {E.Uj};

    if ~oneDirection                        % and in image j
        [prep.o, prep.s] = deal([prep.o, prep.s], [prep.s, prep.o]);
        [UO, US] = deal([UO, US], [US, UO]);
    end

    m = cellfun(@(u) size(u, 2), UO);
    prep.count = sum(m);
    group = floor((cumsum(m) - m) / blockSize);
    first = find([true, diff(group) > 0]); last = [first(2:end) - 1, numel(m)];
    prep.blocks = struct('dirs', cell(1, numel(first)), 'at', [], 'UO', [], 'US', [], 'G', []);

    for k = 1:numel(first)
        dirs = first(k):last(k);
        at = repelem(1:numel(dirs), m(dirs)).';
        prep.blocks(k) = struct('dirs', dirs, 'at', at, 'UO', [UO{dirs}].', 'US', [US{dirs}].', ...
            'G', sparse(at, 1:numel(at), 1, numel(dirs), numel(at)));
    end

    % Products p, q of the upper triangle; full gives their place in a 6 x 6 matrix
    [prep.p, prep.q] = find(triu(true(6)));
    prep.p = prep.p(1:20); prep.q = prep.q(1:20);   % without residual * residual
    index = zeros(6); index(sub2ind([6, 6], prep.p, prep.q)) = 1:20;
    index = max(index, index.'); index(6, 6) = 1;   % not used
    prep.full = index(:);
end

function [cost, H, g, rmse, nBehind] = evaluateAll(cams, prep, pidx, P, sig, needJ, paper)
    % EVALUATEALL Huber cost and normal equations over all matches.
    %   [cost, H, g, rmse, nBehind] = evaluateAll(cams, prep, pidx, P, sig, needJ, paper)
    %   r = u_o - proj(K_o R_o R_s' K_s^-1 u_s) for every match, Huber cost,
    %   and (optionally) H = J'WJ, g = J'Wr for the update R <- expm([dtheta]x) R
    %   (or for the paper's absolute rotation vector when paper is true).
    %
    % Inputs
    %   cams  - 1xN struct array with fields R, f, cx, cy
    %   prep  - struct from prepareResiduals
    %   pidx  - Nx4 map to state columns [tx ty tz f] (0 = not optimised)
    %   P     - number of optimised parameters
    %   sig   - Huber sigma in pixels (Inf = plain least squares)
    %   needJ - true: also compute H and g; false: cost only
    %   paper - true: Jacobians of the paper's parameterisation (Eq. 20-22)
    %
    % Outputs
    %   cost    - total Huber cost
    %   H       - PxP Gauss-Newton matrix J'WJ ([] when needJ is false)
    %   g       - Px1 gradient J'Wr ([] when needJ is false)
    %   rmse    - root mean square residual per coordinate in pixels
    %   nBehind - number of matched points behind the observing camera

    arguments
        cams (1, :) struct
        prep (1, 1) struct
        pidx (:, 4) double
        P (1, 1) double {mustBeInteger, mustBeNonnegative}
        sig (1, 1) double {mustBePositive}
        needJ (1, 1) logical
        paper (1, 1) logical
    end

    H = []; g = [];
    R = cat(3, cams.R);
    f = [cams.f]; cx = [cams.cx]; cy = [cams.cy];
    o = prep.o; s = prep.s;
    nDir = numel(o);

    % Matrix R_o R_s' K_s^-1 from source points to rays, one row per direction
    A = pagemtimes(R(:, :, o), 'none', R(:, :, s), 'transpose');
    a = reshape(A, 9, []).';
    fs = f(s).';
    B = [a(:, 1:6) ./ fs, a(:, 7:9) - a(:, 1:3) .* (cx(s).' ./ fs) - a(:, 4:6) .* (cy(s).' ./ fs)];
    fo = f(o).'; cxo = cx(o).'; cyo = cy(o).';

    S = zeros(nDir * needJ, 20);
    cost = 0; total = 0; nBehind = 0;

    % Blocks of a few thousand matches stay in the CPU cache
    for block = prep.blocks
        dirs = block.dirs; at = block.at;
        ux = block.US(:, 1); uy = block.US(:, 2);
        b = B(dirs, :); b = b(at, :);

        % Ray in the observing camera, divided by its depth: [X Y 1]
        q3 = b(:, 3) .* ux + b(:, 6) .* uy + b(:, 9);
        X = (b(:, 1) .* ux + b(:, 4) .* uy + b(:, 7)) ./ q3;
        Y = (b(:, 2) .* ux + b(:, 5) .* uy + b(:, 8)) ./ q3;
        c = [fo(dirs), cxo(dirs), cyo(dirs)]; c = c(at, :);
        rx = block.UO(:, 1) - (c(:, 1) .* X + c(:, 2));
        ry = block.UO(:, 2) - (c(:, 1) .* Y + c(:, 3));

        e2 = rx.^2 + ry.^2;
        en = sqrt(e2);
        out = en >= sig;
        cost = cost + sum(e2(~out)) + sum(2 * sig * en(out) - sig^2);
        total = total + sum(e2);
        nBehind = nBehind + nnz(q3 <= 0);       % points behind the observing camera
        if ~needJ, continue, end

        w = ones(size(en)); w(out) = sig ./ en(out);

        % Five derivatives per match give all eight parameters of a direction:
        %   columns 1-3: rotation of the observing camera, divided by -f_o
        %   column 4:    f of the observing camera, divided by -1
        %   column 5:    f of the source camera, divided by -f_o / f_s
        % Column 6 is the residual. A turn e_m of the source camera moves the ray
        % q by -(A e_m) x q, so its derivatives are columns 1-3 times f_o * A.
        a3 = a(dirs, 7:9); a3 = a3(at, :);
        XY = X .* Y;
        Jx = [-XY, 1 + X.^2, -Y, X, (a3(:, 1) - X .* a3(:, 3)) ./ q3, rx];
        Jy = [-1 - Y.^2, XY, X, Y, (a3(:, 2) - Y .* a3(:, 3)) ./ q3, ry];
        S(dirs, :) = block.G * (w .* (Jx(:, prep.p) .* Jx(:, prep.q) + Jy(:, prep.p) .* Jy(:, prep.q)));
    end

    rmse = sqrt(total / (2 * prep.count));
    if ~needJ, return; end
    S = reshape(S(:, prep.full).', 6, 6, nDir);

    % Expand to the 8 x 8 blocks of [observing, source] parameters: C' * S * C
    C = zeros(5, 8, nDir);
    fd = reshape(f(o), 1, 1, []);

    if paper
        % Paper (Eq. 20-22): dR/dtheta_m = R [e_m]x turns q about R_o e_m
        C(1:3, 1:3, :) = -fd .* R(:, :, o);
        C(1:3, 5:7, :) = fd .* R(:, :, o);
    else
        C(1:3, 1:3, :) = -fd .* eye(3);
        C(1:3, 5:7, :) = fd .* A;
    end

    C(4, 4, :) = -1;
    C(5, 8, :) = -fd ./ reshape(f(s), 1, 1, []);
    blocks = pagemtimes(C, 'transpose', pagemtimes(S(1:5, 1:5, :), C), 'none');
    gradients = pagemtimes(C, 'transpose', S(1:5, 6, :), 'none');

    index = reshape([pidx(o, :), pidx(s, :)].', 8, 1, []);
    rows = repmat(index, 1, 8, 1); cols = repmat(pagetranspose(index), 8, 1, 1);
    m = rows > 0 & cols > 0;
    H = full(sparse(rows(m), cols(m), blocks(m), P, P));
    H = (H + H.') / 2;
    m = index > 0;
    g = accumarray(index(m), gradients(m), [P, 1]);
end

function cams = anchorToSeed(cams, camList, seed)
    % ANCHORTOSEED Express all rotations relative to the seed camera.
    %   cams = anchorToSeed(cams, camList, seed)
    %   Global rotation is a free gauge with PaperExact; re-express all
    %   rotations relative to the seed (R_i R_j' and every residual unchanged).
    %
    % Inputs
    %   cams    - 1xN struct array with field R
    %   camList - indices of the cameras to re-express
    %   seed    - index of the reference camera
    %
    % Outputs
    %   cams - cameras with R{seed} = I

    arguments
        cams (1, :) struct
        camList (1, :) double {mustBeInteger, mustBePositive}
        seed (1, 1) double {mustBeInteger, mustBePositive}
    end

    Rs = cams(seed).R;
    for c = camList(:).'
        cams(c).R = projectToSO3(cams(c).R * Rs.');
    end
end

function w = logSO3(R)
    % LOGSO3 Rotation vector of a rotation matrix.
    %   w = logSO3(R) returns theta with expm([theta]x) = R, |theta| <= pi.
    %
    % Inputs
    %   R - 3x3 rotation matrix
    %
    % Outputs
    %   w - 3x1 rotation vector (radians)

    arguments
        R (3, 3) double
    end

    c = max(min((trace(R) - 1) / 2, 1), -1);
    a = acos(c);
    v = [R(3,2) - R(2,3); R(1,3) - R(3,1); R(2,1) - R(1,2)];
    if a < 1e-8
        w = v / 2;
    elseif pi - a < 1e-6
        % near pi: axis from the symmetric part (R + I has columns along the axis)
        [~, k] = max(diag(R));
        u = R(:, k) + double((1:3)' == k);
        w = a * u / norm(u);
        if dot(w, v) < 0, w = -w; end
    else
        w = a / (2 * sin(a)) * v;
    end
end

function R = expSO3(w)
    % EXPSO3 Rotation matrix of a rotation vector (Rodrigues formula).
    %   R = expSO3(w) returns expm([w]x).
    %
    % Inputs
    %   w - 3x1 rotation vector (radians)
    %
    % Outputs
    %   R - 3x3 rotation matrix

    arguments
        w (3, 1) double
    end

    a = norm(w);
    if a < 1e-12
        R = eye(3) + [0 -w(3) w(2); w(3) 0 -w(1); -w(2) w(1) 0];
        [U, ~, V] = svd(R); R = U * V.';
        return
    end
    k = w / a;
    K = [0 -k(3) k(2); k(3) 0 -k(1); -k(2) k(1) 0];
    R = eye(3) + sin(a) * K + (1 - cos(a)) * (K * K);
end

%==========================================================================
% Data preparation
%==========================================================================
function edges = buildEdges(pairs, maxMatches)
    % BUILDEDGES Matched points of every image pair, capped per pair.
    %   edges = buildEdges(pairs, maxMatches)
    %
    % Inputs
    %   pairs      - struct array with fields i, j, Ui, Uj (Mx2 points [x y])
    %   maxMatches - maximum number of matches kept per pair (Inf = all)
    %
    % Outputs
    %   edges - struct array with fields i, j, Ui, Uj (2xM points); pairs
    %           without matches are dropped

    arguments
        pairs (1, :) struct
        maxMatches (1, 1) double {mustBePositive}
    end

    edges = struct('i', {}, 'j', {}, 'Ui', {}, 'Uj', {});
    for t = 1:numel(pairs)
        Ui = pairs(t).Ui; Uj = pairs(t).Uj;
        if isempty(Ui), continue; end
        M = size(Ui, 1);
        if isfinite(maxMatches) && M > maxMatches
            idx = unique(round(linspace(1, M, maxMatches)));   % deterministic, spread out
            Ui = Ui(idx, :); Uj = Uj(idx, :);
        end
        edges(end+1) = struct('i', pairs(t).i, 'j', pairs(t).j, ...
            'Ui', double(Ui.'), 'Uj', double(Uj.')); %#ok<AGROW>
    end
end

function e = findEdge(edges, a, b)
    % FINDEDGE Index of the edge that joins two images.
    %   e = findEdge(edges, a, b)
    %
    % Inputs
    %   edges - struct array with fields i, j (i < j)
    %   a, b  - image indices, in either order
    %
    % Outputs
    %   e - index into edges, empty when the images are not linked

    arguments
        edges (1, :) struct
        a (1, 1) double {mustBeInteger, mustBePositive}
        b (1, 1) double {mustBeInteger, mustBePositive}
    end

    e = find(([edges.i] == min(a, b)) & ([edges.j] == max(a, b)), 1);
end

function Rnew = rotationFromRaysMulti(edges, newCam, nbrs, cams)
    % ROTATIONFROMRAYSMULTI Rotation of a new camera from its matched rays.
    %   Rnew = rotationFromRaysMulti(edges, newCam, nbrs, cams)
    %   Absolute rotation R_new (world -> camera) that best maps the world rays
    %   of the matches seen by already initialised neighbours onto the new
    %   camera's rays, over every edge to those neighbours (orthogonal
    %   Procrustes / Kabsch).
    %
    % Inputs
    %   edges  - struct array of matched points from buildEdges
    %   newCam - index of the camera to initialise
    %   nbrs   - indices of its initialised neighbours (may be empty)
    %   cams   - 1xN struct array with fields R, f, cx, cy
    %
    % Outputs
    %   Rnew - 3x3 rotation matrix, [] if it cannot be computed

    arguments
        edges (1, :) struct
        newCam (1, 1) double {mustBeInteger, mustBePositive}
        nbrs (1, :) double {mustBeInteger, mustBePositive}
        cams (1, :) struct
    end

    B = zeros(3); nTot = 0;
    cn = cams(newCam);
    for j = nbrs(:).'
        e = findEdge(edges, newCam, j);
        if isempty(e), continue; end
        if edges(e).i == newCam
            Un = edges(e).Ui; Ur = edges(e).Uj;
        else
            Un = edges(e).Uj; Ur = edges(e).Ui;
        end
        if size(Un, 2) < 3, continue; end
        cr = cams(j);
        rn = [(Un(1, :) - cn.cx) / cn.f; (Un(2, :) - cn.cy) / cn.f; ones(1, size(Un, 2))];
        rr = [(Ur(1, :) - cr.cx) / cr.f; (Ur(2, :) - cr.cy) / cr.f; ones(1, size(Ur, 2))];
        rn = rn ./ vecnorm(rn);
        rw = cr.R.' * (rr ./ vecnorm(rr));                 % rays in world frame
        B = B + rn * rw.';
        nTot = nTot + size(Un, 2);
    end
    if nTot < 3 || ~all(isfinite(B(:))), Rnew = []; return; end
    Rnew = projectToSO3(B);
end

function [cameras, seed] = bundleAdjustmentRKfFast(input, links, keypoints, imageSizes, opts)
    %BUNDLEADJUSTMENTRKFFAST Incremental bundle adjustment of one panorama.
    %
    % Syntax
    %   [cameras, seed] = bundleAdjustmentRKfFast(input, links, keypoints, imageSizes)
    %   [cameras, seed] = bundleAdjustmentRKfFast(..., Name = Value)
    %
    % Description
    %   Refines the rotation and focal length of every camera as in Brown and Lowe
    %   (IJCV 2007, Sec. 4):
    %   - Images are added one at a time, the best match first. After each one, all
    %     cameras added so far are adjusted together (refineCameras).
    %   - A camera has 4 parameters, [theta_x theta_y theta_z f]. The seed keeps its
    %     rotation and only its f changes.
    %   - The error of a match is u_i - K_i R_i R_j' K_j^-1 u_j (Eq. 14-15), measured
    %     in both images, with the Huber cost (Eq. 16).
    %   - Steps are damped with the prior sigma_theta = pi/16 and sigma_f = mean f/10
    %     (Eq. 18).
    %   Flat scenes are adjusted with homographies instead (fitFlatScene).
    %
    % Inputs
    %   input      - Settings struct (see inputs.m). Uses adjustment and
    %                panorama.cameraMotion.
    %   links      - Struct array of matched image pairs with the fields i, j (i < j),
    %                matches (M-by-2 [index_i index_j]) and H (homography, image j to
    %                image i).
    %   keypoints  - Cell array of N keypoint arrays, rows [x y].
    %   imageSizes - N-by-3 array [height width channels].
    %
    % Name-Value Arguments
    %   SigmaHuber        - Huber sigma in pixels (input.adjustment.huberSigma).
    %   MaxLMIters        - Iterations of the final adjustment
    %                       (input.adjustment.maxIterations).
    %   Lambda0           - Initial damping (input.adjustment.lambda).
    %   MaxMatches        - Largest number of matches per image pair
    %                       (input.adjustment.maxMatches).
    %   OneDirection      - true: measure errors in image i only
    %                       (input.adjustment.oneDirection).
    %   Verbose           - false: print only the final result
    %                       (input.adjustment.verbose).
    %   CameraMotion      - How the camera moved (input.panorama.cameraMotion):
    %                         'auto'              - rotation; changes to the flat motion
    %                                               with the lowest BIC if the camera
    %                                               moved along a flat scene
    %                         'rotating'          - rotation, never changed
    %                         'planar'            - flat scene: shift, rotation, scale
    %                         'planarSkew'        - flat scene: affine
    %                         'planarPerspective' - flat scene: homography
    %                         'translation'       - flat scene: shift only.
    %   UserSeed          - Reference image | [] - the image with the most matches.
    %   PriorSigmaF       - Prior sigma of f in pixels | [] - mean f / 10.
    %   PaperExact        - true: follow the paper in every detail (default false, see
    %                       Notes).
    %   FunctionTolerance - Stop when the relative cost drop is smaller (1e-3).
    %   MaxLMItersPerStep - Iterations after each added image (10).
    %   SparseFrom        - Number of images from which on the normal equations are
    %                       stored and solved as a sparse matrix (1000). A full matrix
    %                       is faster for fewer images.
    %   PlanarFocalRatio  - Flat scenes have a larger f / image size (4, a field of
    %                       view below about 14 deg) and.
    %   PlanarMaxSpanDeg  - A smaller angle between the cameras (60). While images are
    %                       added, f must also have doubled.
    %
    % Outputs
    %   cameras - 1-by-N struct array with the fields f, cx, cy, K, R, isPlanar and
    %             H2seed, and for flat scenes H2refined and flatMotion, the name of the
    %             fitted flat motion.
    %   seed    - Index of the reference image.
    %
    % Notes
    %   PaperExact = true failed on wide and 360 deg panoramas (for example an error
    %   of 3419 px instead of 1.22 px). It differs as follows:
    %   - The rotation is one absolute vector theta with additive steps (Eq. 20-22),
    %     instead of small turns R <- expm([dtheta]x) * R.
    %   - A new image starts with the rotation of the image it matches best, instead
    %     of a fit to the matches with all images added so far.
    %   - The cost is plain least squares while images are added.
    %   - The seed can turn as well; the rotations are made relative to it at the end.
    %   Not from the paper in either case: the changes of the damping (10x up or down),
    %   the stopping rules, MaxMatches and CameraMotion.
    %
    % See also: initializeCameraMatrices, refineCameras, fitFlatScene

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
        opts.SparseFrom (1, 1) double {mustBePositive} = 1000        % images from which on the equations are sparse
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

    % ---- Flat scene chosen by the user ----
    if ~ismember(opts.CameraMotion, {'auto', 'rotating'})
        cameras = fitFlatScene(input, pairs, imageSizes, seed, opts);
        return
    end

    cameras = initializeCameraMatrices(input, pairs, imageSizes, seed);
    startFocal = cameras(seed).f;
    detectFlat = strcmp(opts.CameraMotion, 'auto');
    edges = buildEdges(pairs, opts.MaxMatches);
    counts(min(counts, opts.MaxMatches) < 4) = 0; % too few matches for a camera

    % ---- Add the images one at a time ----
    initialized = false(N, 1);
    initialized(seed) = true;
    stepSigma = opts.SigmaHuber;
    if opts.PaperExact, stepSigma = Inf; end

    if opts.Verbose
        fprintf('\n=== Incremental Bundle Adjustment (Brown-Lowe, fast) ===\n');
        fprintf('Step 1/%d: Initialized seed camera %d (f=%.1f px)\n', N, seed, startFocal);
    end

    for step = 2:N
        % The image with the strongest single link to the images added so far
        [bestCount, index] = max(counts .* (~initialized & initialized'), [], 'all');

        if bestCount == 0
            if opts.Verbose
                fprintf('Warning: No more images with matches to add (added %d/%d)\n', step - 1, N);
            end

            break
        end

        [k, bestMatch] = ind2sub([N, N], index);
        cameras(k) = addCamera(cameras, k, bestMatch, find(initialized), pairs, edges, opts);
        initialized(k) = true;
        [cameras, rmse, iterations] = refineCameras(cameras, find(initialized), seed, edges, opts, ...
            min(opts.MaxLMItersPerStep, opts.MaxLMIters), stepSigma);

        if opts.Verbose
            fprintf('Step %d/%d: Added camera %d (best match to %d: %d pairs)  RMSE %.3f px, %d LM iters\n', ...
                step, N, k, bestMatch, bestCount, rmse, iterations);
        end

        % The focal length of a camera that moves along a flat scene runs away
        focal = median([cameras(initialized).f]);

        if detectFlat && step >= 3 && focal > 2 * startFocal
            message = sprintf('Early switch to PLANAR (translating camera): f grew %.0f -> %.0f px,', startFocal, focal);
            [cameras, isFlat, isTried] = tryFlatScene(cameras, find(initialized), message, input, pairs, imageSizes, seed, opts);
            if isFlat, return, end
            detectFlat = ~isTried;
        end

    end

    % ---- Final adjustment of all cameras ----
    added = find(initialized);
    if isscalar(added), return, end

    [cameras, rmse, iterations] = refineCameras(cameras, added, seed, edges, opts, opts.MaxLMIters, opts.SigmaHuber);
    if opts.PaperExact, cameras = anchorToSeed(cameras, added, seed); end

    fprintf('Final bundle adjustment RMSE: %.3f pixels (%d LM iters)\n', rmse, iterations);
    focals = [cameras(added).f];
    fprintf('Focal lengths: mean=%.1f px, std=%.1f px, range=[%.1f, %.1f]\n', ...
        mean(focals), std(focals), min(focals), max(focals));

    if detectFlat
        cameras = tryFlatScene(cameras, added, 'Final solution looks planar (translating camera):', ...
            input, pairs, imageSizes, seed, opts);
    end

end

function camera = addCamera(cameras, k, bestMatch, initialized, pairs, edges, opts)
    %ADDCAMERA Starting rotation and focal length of the next camera.
    %
    % Syntax
    %   camera = addCamera(cameras, k, bestMatch, initialized, pairs, edges, opts)
    %
    % Description
    %   The rotation fits the matched rays (Kabsch / Wahba) of ALL edges to
    %   already initialized images, not only of the best one:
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
    %   cameras     - 1-by-N struct array.
    %   k           - Index of the camera to add.
    %   bestMatch   - Initialized image with the most matches to it.
    %   initialized - Indices of the initialized cameras.
    %   pairs       - Struct array of image pairs with the field H.
    %   edges       - Struct array of matched points from buildEdges.
    %   opts        - Options struct (PaperExact: use the rotation of the best match).
    %
    % Outputs
    %   camera - Camera k with new R, f and K.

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

function [cameras, isFlat, isTried] = tryFlatScene(cameras, added, message, input, pairs, imageSizes, seed, opts)
    %TRYFLATSCENE Use a flat model if the rotating cameras look like one.
    %
    % Syntax
    %   [cameras, isFlat, isTried] = tryFlatScene(cameras, added, message, ...
    %       input, pairs, imageSizes, seed, opts)
    %
    % Description
    %   A camera that moves along a flat scene drives the focal length up, because
    %   small turns of a long lens look like shifts. The scene is taken as flat when
    %   the field of view of one image is tiny (PlanarFocalRatio) and the whole
    %   panorama spans a small angle (PlanarMaxSpanDeg), so that a flat canvas suits
    %   it in either case.
    %
    % Inputs
    %   cameras    - 1-by-N struct array of the rotation model.
    %   added      - Indices of the cameras adjusted so far.
    %   message    - Start of the message to print if the scene looks flat.
    %   input      - Settings struct.
    %   pairs      - Struct array of image pairs (i, j, H, Ui, Uj).
    %   imageSizes - N-by-3 array [height width channels].
    %   seed       - Index of the reference image.
    %   opts       - Options of bundleAdjustmentRKfFast.
    %
    % Outputs
    %   cameras - Cameras of the flat model, or the input if it is not used.
    %   isFlat  - true if the flat model is used.
    %   isTried - true if the scene looked flat.

    arguments
        cameras (1, :) struct
        added (1, :) double {mustBeInteger, mustBePositive}
        message (1, :) char
        input (1, 1) struct
        pairs (1, :) struct
        imageSizes (:, 3) double {mustBeFinite}
        seed (1, 1) double {mustBeInteger, mustBePositive}
        opts (1, 1) struct
    end

    focalRatio = median([cameras(added).f]) / median(max(imageSizes(added, 1:2), [], 2));
    viewAxes = cell2mat(arrayfun(@(c) c.R(3, :)', cameras(added), 'UniformOutput', false)); % viewing directions
    span = max(acosd(min(max(viewAxes' * viewAxes, -1), 1)), [], 'all');
    isTried = focalRatio > opts.PlanarFocalRatio && span < opts.PlanarMaxSpanDeg;
    isFlat = false;
    if ~isTried, return, end

    fprintf('%s f/size = %.1f (per-image FOV %.1f deg), span %.1f deg.\n', ...
        message, focalRatio, 2 * atand(0.5 / focalRatio), span);
    [flat, isFlat] = fitFlatScene(input, pairs, imageSizes, seed, opts);

    if isFlat
        cameras = flat;
    else
        fprintf('Keeping the rotation model.\n');
    end

end

function cams = anchorToSeed(cams, camList, seed)
    %ANCHORTOSEED Express all rotations relative to the seed camera.
    %
    % Syntax
    %   cams = anchorToSeed(cams, camList, seed)
    %
    % Description
    %   Global rotation is a free gauge with PaperExact; re-express all
    %   rotations relative to the seed (R_i R_j' and every residual unchanged).
    %
    % Inputs
    %   cams    - 1-by-N struct array with field R.
    %   camList - Indices of the cameras to re-express.
    %   seed    - Index of the reference camera.
    %
    % Outputs
    %   cams - Cameras with R{seed} = I.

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

function edges = buildEdges(pairs, maxMatches)
    %BUILDEDGES Matched points of every image pair, capped per pair.
    %
    % Syntax
    %   edges = buildEdges(pairs, maxMatches)
    %
    % Inputs
    %   pairs      - Struct array with fields i, j, Ui, Uj (M-by-2 points [x y]).
    %   maxMatches - Maximum number of matches kept per pair (Inf = all).
    %
    % Outputs
    %   edges - Struct array with fields i, j, Ui, Uj (2-by-M points); pairs
    %           without matches are dropped.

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
    %FINDEDGE Index of the edge that joins two images.
    %
    % Syntax
    %   e = findEdge(edges, a, b)
    %
    % Inputs
    %   edges - Struct array with fields i, j (i < j).
    %   a, b  - Image indices, in either order.
    %
    % Outputs
    %   e - Index into edges, empty when the images are not linked.

    arguments
        edges (1, :) struct
        a (1, 1) double {mustBeInteger, mustBePositive}
        b (1, 1) double {mustBeInteger, mustBePositive}
    end

    e = find(([edges.i] == min(a, b)) & ([edges.j] == max(a, b)), 1);
end

function Rnew = rotationFromRaysMulti(edges, newCam, nbrs, cams)
    %ROTATIONFROMRAYSMULTI Rotation of a new camera from its matched rays.
    %
    % Syntax
    %   Rnew = rotationFromRaysMulti(edges, newCam, nbrs, cams)
    %
    % Description
    %   Absolute rotation R_new (world -> camera) that best maps the world rays
    %   of the matches seen by already initialized neighbors onto the new
    %   camera's rays, over every edge to those neighbors (orthogonal
    %   Procrustes / Kabsch).
    %
    % Inputs
    %   edges  - Struct array of matched points from buildEdges.
    %   newCam - Index of the camera to initialize.
    %   nbrs   - Indices of its initialized neighbors (may be empty).
    %   cams   - 1-by-N struct array with fields R, f, cx, cy.
    %
    % Outputs
    %   Rnew - 3-by-3 rotation matrix, [] if it cannot be computed.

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

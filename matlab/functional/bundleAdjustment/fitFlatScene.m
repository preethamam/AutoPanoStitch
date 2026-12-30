function [cameras, isSane] = fitFlatScene(input, pairs, imageSizes, seed, opts)
    %FITFLATSCENE Bundle adjustment of a flat scene.
    %
    % Syntax
    %   [cameras, isSane] = fitFlatScene(input, pairs, imageSizes, seed, opts)
    %
    % Description
    %   With the camera motion 'auto', all flat motions are fitted and the best one
    %   by BIC is returned. Otherwise the motion chosen by the user is fitted. If its
    %   result is degenerate, the next simpler model is tried: projective, affine,
    %   similarity. The simplest one is returned in any case.
    %
    % Inputs
    %   input      - Settings struct.
    %   pairs      - Struct array of image pairs (i, j, H, Ui, Uj).
    %   imageSizes - N-by-3 array [height width channels].
    %   seed       - Index of the reference image.
    %   opts       - Options of bundleAdjustmentRKfFast.
    %
    % Outputs
    %   cameras - 1-by-N struct array with H2refined and flatMotion set and
    %             isPlanar = true.
    %   isSane  - false if the result is degenerate.
    %
    % See also: bundleAdjustmentRKfFast, bundleAdjustmentHFast

    arguments
        input (1, 1) struct
        pairs (1, :) struct
        imageSizes (:, 3) double {mustBeFinite}
        seed (1, 1) double {mustBeInteger, mustBePositive}
        opts (1, 1) struct
    end

    switch opts.CameraMotion
        case 'auto'
            cameras = chooseFlatModel(input, pairs, imageSizes, seed, opts);
            isSane = planarSolutionSane(cameras, imageSizes);
            return
        case 'planarPerspective', models = {'projective', 'affine', 'similarity'};
        case 'planarSkew', models = {'affine', 'similarity'};
        case 'planar', models = {'similarity'};
        case 'translation', models = {'translation'};
    end

    for k = 1:numel(models)
        [cameras, info] = switchToPlanar(input, pairs, imageSizes, seed, opts, models{k});
        fprintf('Flat scene bundle adjustment (%s): RMSE %.3f pixels (%d LM iters)\n', ...
            models{k}, info.rmse, info.iters);

        isSane = planarSolutionSane(cameras, imageSizes);
        if isSane, return, end

        if k < numel(models)
            fprintf('Trying the simpler %s model.\n', models{k + 1});
        end

    end

    warning('bundleAdjustmentRKfFast:FlatScene', ...
        'The images do not fit the camera motion ''%s'' well. The panorama may be distorted.', opts.CameraMotion);
end

function cameras = chooseFlatModel(input, pairs, imageSizes, seed, opts)
    %CHOOSEFLATMODEL Fit the four flat motions and keep the best one by BIC.
    %
    % Syntax
    %   cameras = chooseFlatModel(input, pairs, imageSizes, seed, opts)
    %
    % Description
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
    %   input      - Settings struct.
    %   pairs      - Struct array of image pairs (i, j, H, Ui, Uj).
    %   imageSizes - N-by-3 array [height width channels].
    %   seed       - Index of the reference image.
    %   opts       - BundleAdjustmentRKfFast options.
    %
    % Outputs
    %   cameras - 1-by-N struct array with H2refined set and isPlanar = true.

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
    %SWITCHTOPLANAR Run bundle adjustment with a flat-scene model.
    %
    % Syntax
    %   [cameras, info] = switchToPlanar(input, pairs, imageSizes, seed, opts, model)
    %
    % Description
    %   Re-initializes the cameras and refines the transforms of the images to
    %   the canvas with bundleAdjustmentHFast.
    %
    % Inputs
    %   input      - Settings struct.
    %   pairs      - Struct array of image pairs (i, j, H, Ui, Uj).
    %   imageSizes - N-by-3 array [height width channels].
    %   seed       - Index of the reference image.
    %   opts       - BundleAdjustmentRKfFast options.
    %   model      - 'projective' | 'affine' | 'similarity' | 'translation'.
    %
    % Outputs
    %   cameras - 1-by-N struct array with H2refined and flatMotion set and
    %             isPlanar = true.
    %   info    - Statistics from bundleAdjustmentHFast.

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
        MaxMatches = opts.MaxMatches, SparseFrom = opts.SparseFrom, Verbose = opts.Verbose);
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

function ok = planarSolutionSane(cameras, imageSizes)
    %PLANARSOLUTIONSANE Check that a planar solution is not degenerate.
    %
    % Syntax
    %   ok = planarSolutionSane(cameras, imageSizes)
    %
    % Description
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
    %   cameras    - 1-by-N struct array with field H2refined (3-by-3, image to
    %                canvas). Empty or non-finite entries count as degenerate.
    %   imageSizes - N-by-M array, rows [height width ...].
    %
    % Outputs
    %   ok - true when every image maps to a plausible shape.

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

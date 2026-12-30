function [G, info] = bundleAdjustmentHFast(pairs, imageSizes, seed, G0, opts)
    %BUNDLEADJUSTMENTHFAST Bundle adjustment of a flat scene with homographies.
    %
    % Syntax
    %   G = bundleAdjustmentHFast(pairs, imageSizes, seed, G0)
    %   [G, info] = bundleAdjustmentHFast(..., Name = Value)
    %
    % Description
    %   Applies the method of Brown and Lowe (IJCV 2007, Sec. 4) to homographies
    %   instead of rotating cameras.
    %   As in the paper:
    %   - The error of a match is u_i - Pi(G_i^-1 * G_j * u_j) in pixels (Eq. 14-15).
    %   - The cost is the Huber function (Eq. 16), solved with reweighted least
    %     squares. A step is accepted by its true Huber cost.
    %   - Steps are damped with a prior: (J'J + lambda * Cp^-1) * Phi = -J'r (Eq. 18).
    %   - With Incremental = true, images are added one at a time, the best match
    %     first, and all images added so far are adjusted after each one.
    %   Not as in the paper, which has only a rotation model:
    %   - Each image has 8 (projective), 6 (affine), 4 (similarity) or 2 (translation)
    %     parameters.
    %   - Their prior standard deviations are PriorSigma for scale, rotation and shear,
    %     PriorSigma * s pixels for the shift and PriorSigma / s for the perspective,
    %     where s is the median image size.
    %   - The simpler models keep flat scans from drifting in scale and perspective.
    %     They start from fits to the matches of each pair instead of G0, because a
    %     chain of homographies can drift so far that no simpler model fits it.
    %
    % Inputs
    %   pairs      - 1-by-E struct array with the fields i, j (image indices), Ui, Uj
    %                (K-by-2 matched points [x y]) and optionally w (K-by-1 weights).
    %   imageSizes - N-by-3 array [height width channels].
    %   seed       - Reference image. Its homography is the identity.
    %   G0         - 1-by-N cell array of initial homographies, image to canvas.
    %
    % Name-Value Arguments
    %   Model             - 'projective' (default) | 'affine' | 'similarity' |
    %                       'translation'.
    %   OneDirection      - true (default): measure errors in image i only | false: in
    %                       both images, as in the paper.
    %   Huber             - Huber sigma in pixels (default 2). 0 or Inf: least squares.
    %   MaxIters          - Iterations of the final adjustment (default 50).
    %   MaxItersPerStep   - Iterations after each added image (default 10).
    %   Incremental       - false (default): adjust all images together.
    %   Lambda            - Initial damping (default 1e-3).
    %   PriorSigma        - Prior of scale, rotation and shear (default pi/16).
    %   FunctionTolerance - Stop when the relative cost drop is smaller (default 1e-6).
    %   MaxMatches        - Largest number of matches per pair (default Inf). The random
    %                       subset is the same in every run.
    %   SparseFrom        - Number of images from which on the normal equations are
    %                       sparse (default 1000).
    %   Verbose           - true: print the progress (default false).
    %
    % Outputs
    %   G    - 1-by-N cell array of homographies with H(3,3) = 1. Images without links
    %          to the seed keep G0, expressed relative to the seed.
    %   info - Struct with the fields cost0, cost, rmse0, rmse, iters, time, order,
    %          model and numResiduals (measured points; each has an x and a y error).
    %
    % See also: fitFlatScene, bundleAdjustmentRKfFast

    arguments
        pairs (1, :) struct
        imageSizes (:, 3) double {mustBeFinite}
        seed (1, 1) double {mustBeInteger, mustBePositive}
        G0 (1, :) cell
        opts.Model (1, :) char {mustBeMember(opts.Model, {'projective', 'affine', 'similarity', 'translation'})} = 'projective'
        opts.OneDirection (1, 1) logical = true
        opts.Huber (1, 1) double {mustBeNonnegative} = 2
        opts.MaxIters (1, 1) double {mustBePositive} = 50
        opts.MaxItersPerStep (1, 1) double {mustBePositive} = 10
        opts.Incremental (1, 1) logical = false
        opts.Lambda (1, 1) double {mustBePositive} = 1e-3
        opts.PriorSigma (1, 1) double {mustBePositive} = pi / 16
        opts.FunctionTolerance (1, 1) double {mustBePositive} = 1e-6
        opts.MaxMatches (1, 1) double {mustBePositive} = Inf
        opts.SparseFrom (1, 1) double {mustBePositive} = 1000
        opts.Verbose (1, 1) logical = false
    end

    startTime = tic;
    N = size(imageSizes, 1);

    if numel(G0) ~= N
        error('bundleAdjustmentHFast:G0', 'G0 must be a 1x%d cell of 3x3 homographies.', N);
    end

    % ---- Initial homographies, re-expressed so that G{seed} = I ----------
    Gst = zeros(3, 3, N);

    for i = 1:N
        Gst(:, :, i) = normalizeH(G0{i});
    end

    Gs = Gst(:, :, seed);

    for i = 1:N
        Gst(:, :, i) = normalizeH(Gs \ Gst(:, :, i));
    end

    Gst(:, :, seed) = eye(3);
    G0st = Gst;

    % ---- Model: basis of the local update and its prior sigmas ----------
    s = median(max(imageSizes(:, 1:2), [], 2)); % typical image size
    [B, sig] = modelBasis(opts.Model, opts.PriorSigma, s);

    % ---- Subsample matches (the same subset in every run) ----------------
    for e = 1:numel(pairs)
        M = size(pairs(e).Ui, 1);
        hasW = isfield(pairs, 'w') && ~isempty(pairs(e).w);

        if M > opts.MaxMatches
            idx = randomSubset(M, opts.MaxMatches, pairs(e).i, pairs(e).j);
            pairs(e).Ui = pairs(e).Ui(idx, :);
            pairs(e).Uj = pairs(e).Uj(idx, :);
            if hasW, pairs(e).w = pairs(e).w(idx); end
        end

    end

    % ---- Observations: one per match and direction ----------------------
    obs = buildObservations(pairs, opts.OneDirection);

    if isempty(obs.a)
        G = squeeze(num2cell(Gst, [1 2]))';
        info = struct('cost0', 0, 'cost', 0, 'rmse0', 0, 'rmse', 0, 'iters', 0, ...
            'time', toc(startTime), 'order', seed, 'model', opts.Model, 'numResiduals', 0);
        return
    end

    delta = opts.Huber;
    if ~(delta > 0), delta = Inf; end

    % ---- Image order: seed, then most matches to the adjusted set ---------
    order = addOrder(pairs, N, seed);

    if ~strcmp(opts.Model, 'projective')
        Gst = chainPairFits(Gst, pairs, order, opts.Model);
    end

    [cost0, rmse0] = costOf(Gst, obs, true(1, numel(obs.a)), delta);

    if opts.Verbose
        fprintf('[BA-HF] model=%s, %d images (%d connected), %d residuals, Huber sigma=%g\n', ...
            opts.Model, N, numel(order), numel(obs.a), delta);
        fprintf('[BA-HF] initial cost %.6g, RMSE %.4f px\n', cost0, rmse0);
    end

    totalIters = 0;
    lambda = opts.Lambda;

    if opts.Incremental && numel(order) > 2
        inSet = false(1, N); inSet(order(1)) = true;

        for k = 2:numel(order)
            inSet(order(k)) = true;
            sel = inSet(obs.a) & inSet(obs.b);
            [Gst, it, lambda] = runLM(Gst, obs, sel, inSet, seed, B, sig, delta, lambda, ...
                opts.MaxItersPerStep, opts.FunctionTolerance, opts.SparseFrom);
            totalIters = totalIters + it;

            if opts.Verbose
                [c, r] = costOf(Gst, obs, sel, delta);
                fprintf('[BA-HF] added image %3d (%2d/%d): %2d iters, cost %.6g, RMSE %.4f px\n', ...
                    order(k), k, numel(order), it, c, r);
            end

        end

    end

    % ---- Final joint adjustment over all connected images ----------------
    inSet = false(1, N); inSet(order) = true;
    sel = inSet(obs.a) & inSet(obs.b);
    [Gst, it] = runLM(Gst, obs, sel, inSet, seed, B, sig, delta, max(lambda, opts.Lambda), ...
        opts.MaxIters, opts.FunctionTolerance, opts.SparseFrom);
    totalIters = totalIters + it;

    % Images never connected to the seed keep their initial homography.
    notIn = ~inSet;
    Gst(:, :, notIn) = G0st(:, :, notIn);
    Gst(:, :, seed) = eye(3);

    [cost1, rmse1] = costOf(Gst, obs, true(1, numel(obs.a)), delta);
    G = cell(1, N);

    for i = 1:N
        G{i} = normalizeH(Gst(:, :, i));
    end

    info = struct('cost0', cost0, 'cost', cost1, 'rmse0', rmse0, 'rmse', rmse1, ...
        'iters', totalIters, 'time', toc(startTime), 'order', order, 'model', opts.Model, ...
        'numResiduals', numel(obs.a));

    if opts.Verbose
        fprintf('[BA-HF] final cost %.6g, RMSE %.4f px (initial %.4f), %d LM iterations, %.2f s\n', ...
            cost1, rmse1, rmse0, totalIters, info.time);
    end

end

% ======================================================================
% Levenberg-Marquardt (Eq. 17-18)
% ======================================================================
function [Gst, it, lambda] = runLM(Gst, obs, sel, inSet, seed, B, sig, delta, lambda, maxIters, tol, sparseFrom)
    %RUNLM Levenberg-Marquardt minimization of the robust transfer error.
    %
    % Syntax
    %   [Gst, it, lambda] = runLM(Gst, obs, sel, inSet, seed, B, sig, delta, ...
    %       lambda, maxIters, tol, sparseFrom)
    %
    % Description
    %   Optimizes the homographies of images in inSet (except the seed) using the
    %   observations selected by sel. Parameters are scaled by their prior sigmas
    %   (theta = sig .* phi), so lambda * I on phi equals lambda * Cp^-1 on theta.
    %
    % Inputs
    %   Gst      - 3x3xN image-to-canvas homographies.
    %   obs      - Observation struct from buildObservations.
    %   sel      - 1-by-T logical mask of the observations to use.
    %   inSet    - 1-by-N logical mask of the images to optimize.
    %   seed     - Index of the fixed (gauge) image.
    %   B        - 3x3xP basis of the local update.
    %   sig      - 1-by-P prior standard deviations.
    %   delta    - Huber sigma in pixels (Inf = plain least squares).
    %   lambda   - Initial LM damping.
    %   maxIters - Maximum number of LM iterations.
    %   tol      - Stop when the relative cost decrease is below this.
    %   sparseFrom - Number of images from which on the matrix is sparse.
    %
    % Outputs
    %   Gst    - Refined homographies.
    %   it     - Number of LM iterations run.
    %   lambda - Final LM damping.

    arguments
        Gst (3, 3, :) double
        obs (1, 1) struct
        sel (1, :) logical
        inSet (1, :) logical
        seed (1, 1) double {mustBeInteger, mustBePositive}
        B (3, 3, :) double
        sig (1, :) double
        delta (1, 1) double {mustBePositive}
        lambda (1, 1) double {mustBeNonnegative}
        maxIters (1, 1) double {mustBeNonnegative}
        tol (1, 1) double {mustBeNonnegative}
        sparseFrom (1, 1) double {mustBePositive}
    end

    P = size(B, 3);
    free = find(inSet); free(free == seed) = [];
    it = 0;
    if isempty(free) || ~any(sel), return; end

    col = zeros(1, size(Gst, 3)); col(free) = 1:numel(free);
    nPar = P * numel(free);
    sub = selectObs(obs, sel);

    cost = evaluate(Gst, sub, delta);
    [A, g] = normalEquations(Gst, sub, col, B, sig, delta, nPar, sparseFrom);

    while it < maxIters
        it = it + 1;
        accepted = false;

        while ~accepted
            [phi, isSolved] = solveNormalEquations(A, repmat(lambda, nPar, 1), g);

            if ~isSolved
                lambda = lambda * 10;
                if lambda > 1e10, return; end
                continue
            end

            Gtry = applyUpdate(Gst, free, phi, B, sig);
            costTry = evaluate(Gtry, sub, delta);

            if costTry < cost
                accepted = true;
                relDec = (cost - costTry) / max(cost, eps);
                Gst = Gtry; cost = costTry;
                lambda = max(lambda / 10, 1e-12);

                if relDec < tol
                    return
                end

                [A, g] = normalEquations(Gst, sub, col, B, sig, delta, nPar, sparseFrom);
            else
                lambda = lambda * 10;

                if lambda > 1e10
                    return
                end

            end

        end

    end

end

function Gst = applyUpdate(Gst, free, phi, B, sig)
    %APPLYUPDATE Apply one LM step to the free homographies.
    %
    % Syntax
    %   Gst = applyUpdate(Gst, free, phi, B, sig)
    %
    % Description
    %   G_i <- G_i * (I + sum_k theta_k * B_k), theta = sig .* phi
    %   phi is deliberately not required to be finite: runLM rejects a bad
    %   trial step through its cost instead of stopping with an error.
    %
    % Inputs
    %   Gst  - 3x3xN image-to-canvas homographies.
    %   free - Indices of the F images to update.
    %   phi  - (P*F)x1 step in scaled parameters.
    %   B    - 3x3xP basis of the local update.
    %   sig  - 1-by-P prior standard deviations.
    %
    % Outputs
    %   Gst - Updated homographies, normalized so H(3,3) = 1.

    arguments
        Gst (3, 3, :) double
        free (1, :) double {mustBeInteger, mustBePositive}
        phi (:, 1) double
        B (3, 3, :) double
        sig (1, :) double
    end

    P = size(B, 3);
    theta = reshape(phi, P, []) .* sig(:);
    Bm = reshape(B, 9, P);

    for t = 1:numel(free)
        D = reshape(Bm * theta(:, t), 3, 3);
        Gst(:, :, free(t)) = normalizeH(Gst(:, :, free(t)) * (eye(3) + D));
    end

end

function sub = selectObs(obs, sel)
    %SELECTOBS Selected observations, sorted and grouped by directed image pair.
    %
    % Syntax
    %   sub = selectObs(obs, sel)
    %
    % Inputs
    %   obs - Observation struct from buildObservations.
    %   sel - 1-by-T logical mask of the observations to keep.
    %
    % Outputs
    %   sub - Struct with fields
    %           ua, ub, w    points and weights of the R kept observations
    %           ga, gb       residual / source image of each group
    %           gid          1-by-R group index of each observation
    %           R, nG        number of observations and groups
    %           first, last  observation range of each group.

    arguments
        obs (1, 1) struct
        sel (1, :) logical
    end

    idx = find(sel);
    a = obs.a(idx); b = obs.b(idx);
    [key, ~, gid] = unique([a(:), b(:)], 'rows');
    [gid, o] = sort(gid'); idx = idx(o);
    sub.ua = obs.ua(:, idx); sub.ub = obs.ub(:, idx); sub.w = obs.w(idx);
    sub.ga = key(:, 1)'; sub.gb = key(:, 2)'; sub.gid = gid;
    sub.R = numel(idx); sub.nG = size(key, 1);
    cnt = accumarray(gid(:), 1, [sub.nG, 1])';
    sub.last = cumsum(cnt); sub.first = sub.last - cnt + 1;   % rows of each group
end

function [x, proj, res, M9] = transfer(Gst, sub)
    %TRANSFER Map source points into the residual images.
    %
    % Syntax
    %   [x, proj, res, M9] = transfer(Gst, sub)
    %
    % Description
    %   x = G_a^-1 * G_b * u_b for every observation.
    %
    % Inputs
    %   Gst - 3x3xN image-to-canvas homographies.
    %   sub - Grouped observations from selectObs.
    %
    % Outputs
    %   x    - 3-by-R homogeneous transferred points.
    %   proj - 2-by-R transferred points in pixels.
    %   res  - 2-by-R residuals u_a - proj.
    %   M9   - 9-by-R per-observation Mab = G_a^-1 * G_b (column-major).

    arguments
        Gst (3, 3, :) double
        sub (1, 1) struct
    end

    nG = sub.nG; Mg = zeros(9, nG);

    for t = 1:nG
        Mg(:, t) = reshape(Gst(:, :, sub.ga(t)) \ Gst(:, :, sub.gb(t)), 9, 1);
    end

    M9 = Mg(:, sub.gid); u = sub.ub;
    x = [M9(1, :) .* u(1, :) + M9(4, :) .* u(2, :) + M9(7, :) .* u(3, :);
         M9(2, :) .* u(1, :) + M9(5, :) .* u(2, :) + M9(8, :) .* u(3, :);
         M9(3, :) .* u(1, :) + M9(6, :) .* u(2, :) + M9(9, :) .* u(3, :)];
    proj = x(1:2, :) ./ x(3, :);
    res = sub.ua - proj;
end

function [cost, rn] = evaluate(Gst, sub, delta)
    %EVALUATE Huber cost (Eq. 16) of residuals r = u_a - Pi(G_a^-1 G_b u_b).
    %
    % Syntax
    %   [cost, rn] = evaluate(Gst, sub, delta)
    %
    % Inputs
    %   Gst   - 3x3xN image-to-canvas homographies.
    %   sub   - Grouped observations from selectObs.
    %   delta - Huber sigma in pixels (Inf = plain least squares).
    %
    % Outputs
    %   cost - Weighted total Huber cost.
    %   rn   - 1-by-R residual norms in pixels.

    arguments
        Gst (3, 3, :) double
        sub (1, 1) struct
        delta (1, 1) double {mustBePositive}
    end

    [~, ~, res] = transfer(Gst, sub);
    rn = sqrt(sum(res .^ 2, 1));
    h = rn .^ 2;
    out = rn >= delta;
    h(out) = 2 * delta * rn(out) - delta ^ 2;
    cost = sum(sub.w .* h);
end

function [A, g] = normalEquations(Gst, sub, col, B, sig, delta, nPar, sparseFrom)
    %NORMALEQUATIONS Gauss-Newton matrix and gradient of the robust cost.
    %
    % Syntax
    %   [A, g] = normalEquations(Gst, sub, col, B, sig, delta, nPar, sparseFrom)
    %
    % Description
    %   J'WJ and J'Wr in scaled parameters, accumulated per directed image pair.
    %   Local update G <- G (I + D), D = sum_k theta_k B_k:
    %     image b (source):    dx = Mab * B_k * u_b
    %     image a (residual):  dx = -B_k * x
    %   dr = -dPi(x) * dx, with dPi = [1/x3 0 -p1/x3; 0 1/x3 -p2/x3].
    %   Huber is solved by IRLS: weight om = 1 inside sigma, sigma/|r| outside.
    %
    % Inputs
    %   Gst   - 3x3xN image-to-canvas homographies.
    %   sub   - Grouped observations from selectObs.
    %   col   - 1-by-N parameter block of each image (0 = fixed).
    %   B     - 3x3xP basis of the local update.
    %   sig   - 1-by-P prior standard deviations.
    %   delta - Huber sigma in pixels (Inf = plain least squares).
    %   nPar  - Total number of free parameters.
    %   sparseFrom - Number of images from which on the matrix is sparse.
    %
    % Outputs
    %   A - NPar x nPar matrix J'WJ, sparse for many images.
    %   g - NPar x 1 vector J'Wr.

    arguments
        Gst (3, 3, :) double
        sub (1, 1) struct
        col (1, :) double {mustBeInteger, mustBeNonnegative}
        B (3, 3, :) double
        sig (1, :) double
        delta (1, 1) double {mustBePositive}
        nPar (1, 1) double {mustBeInteger, mustBeNonnegative}
        sparseFrom (1, 1) double {mustBePositive}
    end

    [x, proj, res, M9] = transfer(Gst, sub);
    R = sub.R; P = size(B, 3);
    rn = sqrt(sum(res .^ 2, 1));
    om = ones(1, R); out = rn >= delta; om(out) = delta ./ rn(out);
    wt = (sub.w .* om)';                                      % Rx1 IRLS weights
    x3 = x(3, :); u = sub.ub;

    Ja1 = zeros(R, P); Ja2 = zeros(R, P); Jb1 = zeros(R, P); Jb2 = zeros(R, P);

    for k = 1:P
        Bk = B(:, :, k);
        % source image b
        q = Bk * u;
        dx = [M9(1, :) .* q(1, :) + M9(4, :) .* q(2, :) + M9(7, :) .* q(3, :);
              M9(2, :) .* q(1, :) + M9(5, :) .* q(2, :) + M9(8, :) .* q(3, :);
              M9(3, :) .* q(1, :) + M9(6, :) .* q(2, :) + M9(9, :) .* q(3, :)];
        Jb1(:, k) = -sig(k) * ((dx(1, :) - proj(1, :) .* dx(3, :)) ./ x3)';
        Jb2(:, k) = -sig(k) * ((dx(2, :) - proj(2, :) .* dx(3, :)) ./ x3)';
        % residual image a
        dx = -Bk * x;
        Ja1(:, k) = -sig(k) * ((dx(1, :) - proj(1, :) .* dx(3, :)) ./ x3)';
        Ja2(:, k) = -sig(k) * ((dx(2, :) - proj(2, :) .* dx(3, :)) ./ x3)';
    end

    r1 = res(1, :)'; r2 = res(2, :)';
    n = nPar / P; g = zeros(nPar, 1);
    own = zeros(P, P, n);             % blocks on the diagonal, one per image
    shared = zeros(P, P, sub.nG);     % blocks of two linked images
    isShared = false(1, sub.nG);

    for t = 1:sub.nG
        m = sub.first(t):sub.last(t);
        ca = col(sub.ga(t)); cb = col(sub.gb(t));
        w = wt(m);

        if ca > 0
            ia = P * (ca - 1) + (1:P);
            Wa1 = w .* Ja1(m, :); Wa2 = w .* Ja2(m, :);
            own(:, :, ca) = own(:, :, ca) + Ja1(m, :)' * Wa1 + Ja2(m, :)' * Wa2;
            g(ia) = g(ia) + Wa1' * r1(m) + Wa2' * r2(m);
        end

        if cb > 0
            ib = P * (cb - 1) + (1:P);
            Wb1 = w .* Jb1(m, :); Wb2 = w .* Jb2(m, :);
            own(:, :, cb) = own(:, :, cb) + Jb1(m, :)' * Wb1 + Jb2(m, :)' * Wb2;
            g(ib) = g(ib) + Wb1' * r1(m) + Wb2' * r2(m);

            if ca > 0
                shared(:, :, t) = Ja1(m, :)' * Wb1 + Ja2(m, :)' * Wb2;
                isShared(t) = true;
            end

        end

    end

    ca = reshape(col(sub.ga(isShared)), 1, []); cb = reshape(col(sub.gb(isShared)), 1, []);
    shared = shared(:, :, isShared);
    blocks = cat(3, own, shared, pagetranspose(shared));
    rows = P * (reshape([1:n, ca, cb], 1, 1, []) - 1) + repmat((1:P)', 1, P);
    cols = P * (reshape([1:n, cb, ca], 1, 1, []) - 1) + repmat(1:P, P, 1);
    A = sparse(rows(:), cols(:), blocks(:), nPar, nPar);
    A = (A + A') / 2;
    if n + 1 < sparseFrom, A = full(A); end % faster for few images; the seed has no parameters
end

function [cost, rmse] = costOf(Gst, obs, sel, delta)
    %COSTOF Huber cost and RMSE of a subset of the observations.
    %
    % Syntax
    %   [cost, rmse] = costOf(Gst, obs, sel, delta)
    %
    % Inputs
    %   Gst   - 3x3xN image-to-canvas homographies.
    %   obs   - Observation struct from buildObservations.
    %   sel   - 1-by-T logical mask of the observations to use.
    %   delta - Huber sigma in pixels (Inf = plain least squares).
    %
    % Outputs
    %   cost - Total Huber cost.
    %   rmse - Root mean square residual norm in pixels.

    arguments
        Gst (3, 3, :) double
        obs (1, 1) struct
        sel (1, :) logical
        delta (1, 1) double {mustBePositive}
    end

    sub = selectObs(obs, sel);
    [cost, rn] = evaluate(Gst, sub, delta);
    rmse = sqrt(mean(rn .^ 2));
end

% ======================================================================
% Setup helpers
% ======================================================================
function obs = buildObservations(pairs, oneDirection)
    %BUILDOBSERVATIONS Flatten all matches into one observation list.
    %
    % Syntax
    %   obs = buildObservations(pairs, oneDirection)
    %
    % Inputs
    %   pairs        - Struct array with fields i, j, Ui, Uj (K-by-2 points) and
    %                  optional w (K-by-1 weights).
    %   oneDirection - true: residuals in image i only; false: both images.
    %
    % Outputs
    %   obs - Struct with fields
    %           a, b  1-by-T residual / source image of each observation
    %           ua    2-by-T observed points in image a
    %           ub    3-by-T homogeneous source points in image b
    %           w     1-by-T weights.

    arguments
        pairs (1, :) struct
        oneDirection (1, 1) logical
    end

    nP = numel(pairs);
    A = cell(1, nP); Bc = cell(1, nP); UA = cell(1, nP); UB = cell(1, nP); W = cell(1, nP);

    for e = 1:nP
        Ui = double(pairs(e).Ui); Uj = double(pairs(e).Uj);
        M = size(Ui, 1);
        if M == 0, continue; end

        if isfield(pairs, 'w') && ~isempty(pairs(e).w)
            w = double(pairs(e).w(:)');
        else
            w = ones(1, M);
        end

        i = pairs(e).i; j = pairs(e).j;
        % residual measured in image i: u_i - Pi(G_i^-1 G_j u_j)
        a = repmat(i, 1, M); b = repmat(j, 1, M);
        ua = Ui'; ub = [Uj'; ones(1, M)]; ww = w;

        if ~oneDirection
            % and in image j: u_j - Pi(G_j^-1 G_i u_i)
            a = [a, repmat(j, 1, M)]; b = [b, repmat(i, 1, M)];
            ua = [ua, Uj']; ub = [ub, [Ui'; ones(1, M)]]; ww = [ww, w];
        end

        A{e} = a; Bc{e} = b; UA{e} = ua; UB{e} = ub; W{e} = ww;
    end

    obs.a = [A{:}]; obs.b = [Bc{:}];
    obs.ua = [UA{:}]; obs.ub = [UB{:}]; obs.w = [W{:}];
    if isempty(obs.ua), obs.ua = zeros(2, 0); obs.ub = zeros(3, 0); end
end

function order = addOrder(pairs, N, seed)
    %ADDORDER Order in which images join the adjustment.
    %
    % Syntax
    %   order = addOrder(pairs, N, seed)
    %
    % Description
    %   Seed first; then repeatedly the image with the most matches to the set.
    %
    % Inputs
    %   pairs - Struct array with fields i, j, Ui.
    %   N     - Number of images.
    %   seed  - Index of the reference image.
    %
    % Outputs
    %   order - Image indices; images not connected to the seed are left out.

    arguments
        pairs (1, :) struct
        N (1, 1) double {mustBeInteger, mustBePositive}
        seed (1, 1) double {mustBeInteger, mustBePositive}
    end

    % Links of each image: those of image k are starts(k) to starts(k + 1) - 1
    count = cellfun('size', {pairs.Ui}, 1);
    [from, sorted] = sort([pairs.i, pairs.j]);
    to = [pairs.j, pairs.i]; to = to(sorted);
    count = [count, count]; count = count(sorted);
    starts = cumsum([1, accumarray(from(:), 1, [N, 1])']);

    score = zeros(1, N); order = zeros(1, N); new = seed;

    for k = 1:N
        order(k) = new; score(new) = -Inf;

        for e = starts(new):starts(new + 1) - 1
            score(to(e)) = score(to(e)) + count(e);
        end

        [best, new] = max(score);
        if best <= 0, break; end
    end

    order = order(1:k);
end

function [B, sig] = modelBasis(model, sp, s)
    %MODELBASIS Basis of the local homography update and its prior sigmas.
    %
    % Syntax
    %   [B, sig] = modelBasis(model, sp, s)
    %
    % Inputs
    %   model - 'projective' | 'affine' | 'similarity' | 'translation'.
    %   sp    - Prior standard deviation of the linear terms.
    %   s     - Typical image size in pixels.
    %
    % Outputs
    %   B   - 3x3xP basis matrices (P = 8, 6, 4 or 2).
    %   sig - 1-by-P prior standard deviations.

    arguments
        model (1, :) char
        sp (1, 1) double {mustBePositive}
        s (1, 1) double {mustBePositive}
    end

    E = @(m, n) full(sparse(m, n, 1, 3, 3));

    switch model
        case 'projective'
            B = cat(3, E(1,1), E(1,2), E(1,3), E(2,1), E(2,2), E(2,3), E(3,1), E(3,2));
            sig = [sp, sp, sp * s, sp, sp, sp * s, sp / s, sp / s];
        case 'affine'
            B = cat(3, E(1,1), E(1,2), E(1,3), E(2,1), E(2,2), E(2,3));
            sig = [sp, sp, sp * s, sp, sp, sp * s];
        case 'similarity'
            B = cat(3, E(1,1) + E(2,2), E(2,1) - E(1,2), E(1,3), E(2,3));
            sig = [sp, sp, sp * s, sp * s];
        case 'translation'
            B = cat(3, E(1,3), E(2,3));
            sig = [sp * s, sp * s];
        otherwise
            error('bundleAdjustmentHFast:Model', 'Model must be ''projective'', ''affine'', ''similarity'' or ''translation''.');
    end

end

function Gst = chainPairFits(Gst, pairs, order, model)
    %CHAINPAIRFITS Initial transforms chained from fits to the image pairs.
    %
    % Syntax
    %   Gst = chainPairFits(Gst, pairs, order, model)
    %
    % Description
    %   Each image is attached to the image before it in the order with which it
    %   shares the most matches.
    %
    % Inputs
    %   Gst   - 3x3xN image-to-canvas homographies; the first image of the order
    %           keeps its homography, the others in the order are replaced.
    %   pairs - Struct array with fields i, j, Ui, Uj.
    %   order - Image indices from addOrder, seed first.
    %   model - 'affine' | 'similarity' | 'translation'.
    %
    % Outputs
    %   Gst - 3x3xN transforms of the requested model.

    arguments
        Gst (3, 3, :) double
        pairs (1, :) struct
        order (1, :) double {mustBeInteger, mustBePositive}
        model (1, :) char {mustBeMember(model, {'affine', 'similarity', 'translation'})}
    end

    % For each image, the link with the most matches to an image before it in the order
    count = cellfun('size', {pairs.Ui}, 1);
    place = zeros(1, size(Gst, 3)); place(order) = 1:numel(order);
    places = [place([pairs.i]); place([pairs.j])]; % 0: not in the order
    [later, side] = max(places, [], 1);
    strongest = sortrows([later; -count; 1:numel(pairs); side]');
    strongest = strongest(all(places(:, strongest(:, 3)) > 0, 1), :);
    strongest = strongest([true; diff(strongest(:, 1)) > 0], 3:4);

    for k = 1:size(strongest, 1)
        pair = pairs(strongest(k, 1));

        if strongest(k, 2) == 1
            Gst(:, :, pair.i) = Gst(:, :, pair.j) * fitModel(double(pair.Ui), double(pair.Uj), model);
        else
            Gst(:, :, pair.j) = Gst(:, :, pair.i) * fitModel(double(pair.Uj), double(pair.Ui), model);
        end

    end

end

function H = fitModel(u, X, model)
    %FITMODEL Least-squares affine, similarity or translation between points.
    %
    % Syntax
    %   H = fitModel(u, X, model)
    %
    % Inputs
    %   u     - M-by-2 points [x y].
    %   X     - M-by-2 points [x y] that u is mapped to.
    %   model - 'affine' | 'similarity' | 'translation'.
    %
    % Outputs
    %   H - 3-by-3 matrix of the requested model.

    arguments
        u (:, 2) double {mustBeFinite}
        X (:, 2) double {mustBeFinite}
        model (1, :) char {mustBeMember(model, {'affine', 'similarity', 'translation'})}
    end

    M = size(u, 1);

    switch model
        case 'affine'
            T = [u, ones(M, 1)] \ X;              % 3x2
            H = [T'; 0 0 1];
        case 'similarity'
            % X = a*x - b*y + tx ; Y = b*x + a*y + ty
            Aq = [u(:, 1), -u(:, 2), ones(M, 1), zeros(M, 1);
                  u(:, 2),  u(:, 1), zeros(M, 1), ones(M, 1)];
            q = Aq \ [X(:, 1); X(:, 2)];
            H = [q(1), -q(2), q(3); q(2), q(1), q(4); 0 0 1];
        case 'translation'
            H = [eye(2), mean(X - u, 1)'; 0 0 1];
    end

end

function H = normalizeH(H)
    %NORMALIZEH Scale a homography so that H(3,3) = 1.
    %
    % Syntax
    %   H = normalizeH(H)
    %
    % Description
    %   Leaves H unchanged when H(3,3) is close to zero.
    %
    % Inputs
    %   H - 3-by-3 homography.
    %
    % Outputs
    %   H - Scaled 3-by-3 homography.

    arguments
        H (3, 3) double
    end

    if abs(H(3, 3)) > eps
        H = H / H(3, 3);
    end
end

function idx = randomSubset(M, count, imgI, imgJ)
    %RANDOMSUBSET Random subset of matches, the same in every run.
    %
    % Syntax
    %   idx = randomSubset(M, count, imgI, imgJ)
    %
    % Inputs
    %   M          - Number of matches.
    %   count      - Number of matches to select (<= M).
    %   imgI, imgJ - Image indices, used as the random seed.
    %
    % Outputs
    %   idx - 1-by-count indices into 1:M, without repeats.

    arguments
        M (1, 1) double {mustBeInteger, mustBeNonnegative}
        count (1, 1) double {mustBeInteger, mustBeNonnegative}
        imgI (1, 1) double {mustBeInteger}
        imgJ (1, 1) double {mustBeInteger}
    end

    seed = mod(uint32(1664525) * uint32(imgI) + uint32(1013904223) * uint32(imgJ), uint32(2 ^ 31 - 1));
    stream = RandStream('threefry', 'Seed', double(max(seed, 1)));
    idx = randperm(stream, M, count);
end

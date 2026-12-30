function [cameras, rmse, it] = refineCameras(cameras, camList, seed, edges, opts, maxIters, sigHuber)
    %REFINECAMERAS Levenberg-Marquardt refinement of rotating cameras.
    %
    % Syntax
    %   [cameras, rmse, it] = refineCameras(cameras, camList, seed, edges, opts, maxIters, sigHuber)
    %
    % Description
    %   Refines R and f of the cameras in camList with the damped normal equations
    %   of Brown and Lowe (Eq. 18). The residuals and derivatives of all matches are
    %   computed together.
    %
    % Inputs
    %   cameras  - 1-by-N struct array with fields R, f, K, cx, cy.
    %   camList  - Indices of the cameras to optimize.
    %   seed     - Index of the gauge camera (R fixed unless PaperExact).
    %   edges    - Struct array of matched points from buildEdges.
    %   opts     - Options struct (PaperExact, PriorSigmaF, OneDirection, Lambda0,
    %              FunctionTolerance, SparseFrom).
    %   maxIters - Maximum number of LM iterations.
    %   sigHuber - Huber sigma in pixels (Inf = plain least squares).
    %
    % Outputs
    %   cameras - Refined cameras.
    %   rmse    - Root mean square residual per coordinate (pixels) of the
    %             accepted solution.
    %   it      - Number of LM iterations run.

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
    % vector, 0 = not optimized. Seed keeps R fixed (only f free), except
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
    isFull = numel(camList) < opts.SparseFrom; % a full matrix is faster for few cameras
    if isFull, H = full(H); end
    for it = 1:maxIters
        [delta, isSolved] = solveNormalEquations(H, lambda * D, g);
        if ~isSolved                       % not positive definite: damp more
            lambda = lambda * 10;
            if lambda > 1e12, break; end
            continue
        end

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

        [costT, ~, ~, rmseT, nBehindT] = evaluateAll(camT, prep, pidx, P, sigHuber, false, paper);

        % Cheirality: a step that puts more matched points behind a camera
        % is rejected. Their projections are meaningless (the residual
        % formula flips them through the image center), so a Huber cost
        % drop there can lead LM into the degenerate small-f solution.
        if costT < cost && nBehindT <= nBehind
            rel = (cost - costT) / max(cost, eps);
            cameras = camT;
            lambda = max(lambda / 10, 1e-12);
            rmse = rmseT;
            if rel < opts.FunctionTolerance || it == maxIters, break; end
            [cost, H, g, ~, nBehind] = evaluateAll(cameras, prep, pidx, P, sigHuber, true, paper);
            if isFull, H = full(H); end
        else
            lambda = lambda * 10;
            if lambda > 1e12, break; end
        end
    end
end

function cams = applyDelta(cams, delta, camList, pidx, paper)
    %APPLYDELTA Apply one LM step to the camera parameters.
    %
    % Syntax
    %   cams = applyDelta(cams, delta, camList, pidx, paper)
    %
    % Description
    %   delta is deliberately not required to be finite: refineCameras rejects a bad
    %   trial step through its cost instead of stopping with an error.
    %
    % Inputs
    %   cams    - 1-by-N struct array with fields R, f, K, cx, cy.
    %   delta   - P-by-1 parameter step.
    %   camList - Indices of the cameras to update.
    %   pidx    - N-by-4 map to state columns [tx ty tz f] (0 = not optimized).
    %   paper   - true: additive update of the absolute rotation vector;
    %             false: left-multiplicative update R <- expm([dtheta]x) R.
    %
    % Outputs
    %   cams - Updated cameras (f is kept >= 1 pixel).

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
    %PREPARERESIDUALS Matched points of every pair and direction.
    %
    % Syntax
    %   prep = prepareResiduals(E, oneDirection)
    %
    % Inputs
    %   E            - Struct array of edges with fields i, j, Ui, Uj (2-by-M).
    %   oneDirection - true: residuals in image i only; false: both images.
    %
    % Outputs
    %   prep - Struct with fields
    %            o, s    observing / source camera of each direction
    %            count   number of matches over all directions
    %            blocks  struct array of matches in groups of about blockSize: dirs
    %                    (directions), at (index into dirs), UO and US (observed and
    %                    source points, rows [x y]), G (matrix that sums per direction)
    %            p, q, full  index maps of the products of the derivatives.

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
    %EVALUATEALL Huber cost and normal equations over all matches.
    %
    % Syntax
    %   [cost, H, g, rmse, nBehind] = evaluateAll(cams, prep, pidx, P, sig, needJ, paper)
    %
    % Description
    %   r = u_o - proj(K_o R_o R_s' K_s^-1 u_s) for every match, Huber cost,
    %   and (optionally) H = J'WJ, g = J'Wr for the update R <- expm([dtheta]x) R
    %   (or for the paper's absolute rotation vector when paper is true).
    %
    % Inputs
    %   cams  - 1-by-N struct array with fields R, f, cx, cy.
    %   prep  - Struct from prepareResiduals.
    %   pidx  - N-by-4 map to state columns [tx ty tz f] (0 = not optimized).
    %   P     - Number of optimized parameters.
    %   sig   - Huber sigma in pixels (Inf = plain least squares).
    %   needJ - true: also compute H and g; false: cost only.
    %   paper - true: Jacobians of the paper's parameterization (Eq. 20-22).
    %
    % Outputs
    %   cost    - Total Huber cost.
    %   H       - P-by-P Gauss-Newton matrix J'WJ, sparse ([] when needJ is
    %             false).
    %   g       - P-by-1 gradient J'Wr ([] when needJ is false).
    %   rmse    - Root mean square residual per coordinate in pixels.
    %   nBehind - Number of matched points behind the observing camera.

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
    H = sparse(rows(m), cols(m), blocks(m), P, P);
    H = (H + H.') / 2;
    m = index > 0;
    g = accumarray(index(m), gradients(m), [P, 1]);
end

function w = logSO3(R)
    %LOGSO3 Rotation vector of a rotation matrix.
    %
    % Syntax
    %   w = logSO3(R)
    %
    % Description
    %   Returns theta with expm([theta]x) = R, |theta| <= pi.
    %
    % Inputs
    %   R - 3-by-3 rotation matrix.
    %
    % Outputs
    %   w - 3-by-1 rotation vector (radians).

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
    %EXPSO3 Rotation matrix of a rotation vector (Rodrigues formula).
    %
    % Syntax
    %   R = expSO3(w)
    %
    % Description
    %   Returns expm([w]x).
    %
    % Inputs
    %   w - 3-by-1 rotation vector (radians).
    %
    % Outputs
    %   R - 3-by-3 rotation matrix.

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

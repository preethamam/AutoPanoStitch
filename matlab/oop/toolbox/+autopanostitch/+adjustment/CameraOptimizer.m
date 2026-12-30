classdef CameraOptimizer
    %CAMERAOPTIMIZER Levenberg-Marquardt adjustment of rotations and focal lengths.
    %
    % Syntax
    %   optimizer = autopanostitch.adjustment.CameraOptimizer()
    %   [cameras, rmse, iterations] = optimizer.refine(cameras, indices, seed, edges, maxIterations, sigmaHuber)
    %
    % See also: autopanostitch.adjustment.RotatingAdjuster

    properties
        % First damping factor
        Lambda (1, 1) double {mustBePositive} = 1e-3
        % true: errors in one image only
        OneDirection (1, 1) logical = false
        % Standard deviation of the focal length for the damping, []: a tenth of its mean
        PriorSigmaF double {mustBeScalarOrEmpty, mustBePositive} = []
        % true: parameters and derivatives as in the paper
        PaperExact (1, 1) logical = false
        % Smallest relative decrease of the cost
        FunctionTolerance (1, 1) double {mustBePositive} = 1e-3
        % Number of cameras from which on the normal equations are sparse
        SparseFrom (1, 1) double {mustBePositive} = autopanostitch.adjustment.NormalEquations.SparseFrom
    end

    methods
        function [cameras, rmse, it] = refine(obj, cameras, camList, seed, edges, maxIters, sigHuber)
            %REFINE Adjust some of the cameras to their matches.
            %
            % Syntax
            %   [cameras, rmse, it] = obj.refine(cameras, camList, seed, edges, maxIters, sigHuber)
            %
            % Inputs
            %   cameras  - 1-by-N Camera array.
            %   camList  - Indices of the cameras to adjust.
            %   seed     - Camera whose rotation stays fixed (not with PaperExact).
            %   edges    - Struct array with the fields i, j, Ui and Uj (2-by-M points).
            %   maxIters - Largest number of iterations.
            %   sigHuber - Limit of the Huber cost in pixels, Inf: squared errors.
            %
            % Outputs
            %   cameras - Adjusted cameras.
            %   rmse    - Root mean square error per coordinate in pixels.
            %   it      - Number of iterations.

            arguments
                obj (1, 1)
                cameras (1, :) autopanostitch.rendering.Camera
                camList (1, :) double {mustBeInteger, mustBePositive}
                seed (1, 1) double {mustBeInteger, mustBePositive}
                edges (1, :) struct
                maxIters (1, 1) double {mustBePositive}
                sigHuber (1, 1) double {mustBePositive}
            end

            N = numel(cameras);
            act = false(1, N); act(camList) = true;
            E = edges(act([edges.i]) & act([edges.j]));
            rmse = 0; it = 0;
            if isempty(E), return, end

            % Plain arrays are much faster than objects in the loop below
            state = struct('R', cat(3, cameras.R), 'F', [cameras.F], 'Cx', [cameras.Cx], 'Cy', [cameras.Cy]);

            % Parameter layout: pidx(c,:) = columns of [tx ty tz f] in the state
            % vector, 0 = not optimized. Seed keeps R fixed (only f free), except
            % with PaperExact (no gauge fixing).
            pidx = zeros(N, 4); P = 0;

            for c = camList

                if c == seed && ~obj.PaperExact
                    pidx(c, 4) = P + 1; P = P + 1;
                else
                    pidx(c, :) = P + (1:4); P = P + 4;
                end
            end

            % Paper prior C_p: sigma_theta = pi/16, sigma_f = fbar/10, used as LM damping
            sigF = obj.PriorSigmaF;
            if isempty(sigF), sigF = mean(state.F(camList)) / 10; end
            D = zeros(P, 1);
            rotCols = pidx(camList, 1:3); rotCols = rotCols(rotCols > 0);
            D(rotCols) = 1 / (pi / 16) ^ 2;
            D(pidx(camList, 4)) = 1 / sigF ^ 2;

            prep = obj.prepareResiduals(E, obj.OneDirection);
            lambda = obj.Lambda;
            [cost, H, g, rmse, nBehind] = obj.evaluate(state, prep, pidx, P, sigHuber, true);

            for it = 1:maxIters
                [step, isSolved] = autopanostitch.adjustment.NormalEquations.solve(H, lambda * D, g);
                accepted = false;

                if isSolved % positive definite
                    trial = obj.applyDelta(state, step, camList, pidx);

                    % Trust region on focal length: a step that changes any f by more
                    % than 2x (e.g. an undamped Gauss-Newton jump to the f = 1 floor) is
                    % treated as a failed step, so lambda grows and the step shrinks.
                    % Without this a single such step can be accepted (the Huber cost
                    % drops) and BA ends in the degenerate f -> 1 px solution.
                    fRatio = trial.F(camList) ./ state.F(camList);

                    if ~any(fRatio > 2 | fRatio < 0.5)
                        [costT, ~, ~, rmseT, nBehindT] = obj.evaluate(trial, prep, pidx, P, sigHuber, false);

                        % Cheirality: a step that puts more matched points behind a camera
                        % is rejected. Their projections are meaningless (the residual
                        % formula flips them through the image center), so a Huber cost
                        % drop there can lead LM into the degenerate small-f solution.
                        accepted = costT < cost && nBehindT <= nBehind;
                    end
                end

                if ~accepted
                    lambda = lambda * 10;
                    if lambda > 1e12, break, end
                    continue
                end

                decrease = (cost - costT) / max(cost, eps);
                state = trial;
                lambda = max(lambda / 10, 1e-12);
                rmse = rmseT;
                if decrease < obj.FunctionTolerance || it == maxIters, break, end
                [cost, H, g, ~, nBehind] = obj.evaluate(state, prep, pidx, P, sigHuber, true);
            end

            for c = camList
                cameras(c) = autopanostitch.rendering.Camera(state.F(c), state.Cx(c), state.Cy(c), state.R(:, :, c));
            end
        end
    end

    methods (Access = private)
        function state = applyDelta(obj, state, delta, camList, pidx)
            %APPLYDELTA Add a step to the parameters.
            %
            % Syntax
            %   state = obj.applyDelta(state, delta, camList, pidx)
            %
            % Inputs
            %   state   - Struct with R (3-by-3-by-N), F, Cx and Cy (1-by-N).
            %   delta   - Step for all parameters.
            %   camList - Adjusted cameras.
            %   pidx    - N-by-4 parameter numbers, 0: fixed.
            %
            % Outputs
            %   state - Changed parameters; focal lengths are at least 1 pixel.

            arguments
                obj (1, 1)
                state (1, 1) struct
                delta (:, 1) double
                camList (1, :) double
                pidx (:, 4) double
            end

            for c = camList

                if pidx(c, 1) > 0
                    d = delta(pidx(c, 1:3));

                    if obj.PaperExact
                        % paper: absolute theta, R = expm([theta]x), theta <- theta + dtheta
                        theta = autopanostitch.utils.Rotation.toVector(state.R(:, :, c));
                        state.R(:, :, c) = autopanostitch.utils.Rotation.fromVector(theta + d);
                    else
                        % left-multiplicative: R <- expm([dtheta]x) R
                        state.R(:, :, c) = autopanostitch.utils.Rotation.fromVector(d) * state.R(:, :, c);
                    end
                end

                state.F(c) = max(state.F(c) + delta(pidx(c, 4)), 1);
            end
        end

        function [cost, H, g, rmse, nBehind] = evaluate(obj, state, prep, pidx, P, sig, needJ)
            %EVALUATE Huber cost and normal equations over all matches.
            %
            % Syntax
            %   [cost, H, g, rmse, nBehind] = obj.evaluate(state, prep, pidx, P, sig, needJ)
            %
            % Description
            %   r = u_o - proj(K_o R_o R_s' K_s^-1 u_s) for every match, Huber cost,
            %   and (optionally) H = J'WJ, g = J'Wr for the update R <- expm([dtheta]x) R
            %   (or for the paper's absolute rotation vector when paper is true).
            %
            % Inputs
            %   state   - Struct with R (3-by-3-by-N), F, Cx and Cy (1-by-N).
            %   prep  - Struct from prepareResiduals.
            %   pidx  - N-by-4 map to state columns [tx ty tz f] (0 = not optimized).
            %   P     - Number of optimized parameters.
            %   sig   - Huber sigma in pixels (Inf = plain least squares).
            %   needJ - true: also compute H and g; false: cost only.
            %
            % Outputs
            %   cost    - Total Huber cost.
            %   H       - P-by-P Gauss-Newton matrix J'WJ, sparse for many cameras
            %             ([] when needJ is false).
            %   g       - P-by-1 gradient J'Wr ([] when needJ is false).
            %   rmse    - Root mean square residual per coordinate in pixels.
            %   nBehind - Number of matched points behind the observing camera.

            arguments
                obj (1, 1)
                state (1, 1) struct
                prep (1, 1) struct
                pidx (:, 4) double
                P (1, 1) double {mustBeInteger, mustBeNonnegative}
                sig (1, 1) double {mustBePositive}
                needJ (1, 1) logical
            end

            H = []; g = [];
            R = state.R;
            f = state.F; cx = state.Cx; cy = state.Cy;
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

            if obj.PaperExact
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
            if nnz(pidx(:, 4)) < obj.SparseFrom, H = full(H); end % faster for few cameras
            m = index > 0;
            g = accumarray(index(m), gradients(m), [P, 1]);
        end
    end

    methods (Static, Access = private)
        function prep = prepareResiduals(E, oneDirection)
            %PREPARERESIDUALS Matched points of every pair and direction.
            %
            % Syntax
            %   prep = obj.prepareResiduals(E, oneDirection)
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
    end
end

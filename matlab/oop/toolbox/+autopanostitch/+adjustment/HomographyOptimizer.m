classdef HomographyOptimizer
    %HOMOGRAPHYOPTIMIZER Levenberg-Marquardt adjustment of one homography per image.
    %
    % Syntax
    %   optimizer = autopanostitch.adjustment.HomographyOptimizer(model)
    %   [G, info] = optimizer.refine(pairs, imageSizes, seed, G0)
    %
    % Description
    %   Minimizes the Huber cost of u_i - G_i^-1 * G_j * u_j over all matches.
    %
    % Inputs
    %   model - MotionModel object.
    %
    % See also: autopanostitch.adjustment.FlatAdjuster

    properties (SetAccess = immutable)
        Model
    end

    properties
        % Limit of the Huber cost in pixels
        Huber (1, 1) double {mustBePositive} = 2
        % Largest number of iterations
        MaxIters (1, 1) double {mustBePositive} = 50
        % Largest number of matches per pair
        MaxMatches (1, 1) double {mustBePositive} = Inf
        % First damping factor
        Lambda (1, 1) double {mustBePositive} = 1e-3
        % Standard deviation of the parameters
        PriorSigma (1, 1) double {mustBePositive} = pi / 16
        % Smallest relative decrease of the cost
        FunctionTolerance (1, 1) double {mustBePositive} = 1e-6
        % Number of images from which on the normal equations are sparse
        SparseFrom (1, 1) double {mustBePositive} = autopanostitch.adjustment.NormalEquations.SparseFrom
    end

    methods
        function obj = HomographyOptimizer(model)
            arguments
                model (1, 1) autopanostitch.adjustment.MotionModel
            end

            obj.Model = model;
        end

        function [Gst, info] = refine(obj, pairs, imageSizes, seed, Gst)
            %REFINE Adjust the homographies to the matches.
            %
            % Syntax
            %   [Gst, info] = obj.refine(pairs, imageSizes, seed, Gst)
            %
            % Inputs
            %   pairs      - Struct array, see LinkGeometry.
            %   imageSizes - N-by-3 image sizes.
            %   seed       - Image whose homography stays the identity.
            %   Gst        - 3-by-3-by-N start values, from each image to the plane.
            %
            % Outputs
            %   Gst  - 3-by-3-by-N adjusted homographies. Images without a connection to
            %          the seed keep their start value.
            %   info - Struct with the fields cost, rmse0, rmse, iters, order (connected
            %          images) and numResiduals.

            arguments
                obj (1, 1)
                pairs (1, :) struct
                imageSizes (:, 3) double {mustBeFinite}
                seed (1, 1) double {mustBeInteger, mustBePositive}
                Gst (3, 3, :) double
            end

            N = size(imageSizes, 1);
            for i = 1:N, Gst(:, :, i) = obj.normalizeH(Gst(:, :, i)); end

            % Re-expressed so that the homography of the seed is the identity
            Gs = Gst(:, :, seed);
            for i = 1:N, Gst(:, :, i) = obj.normalizeH(Gs \ Gst(:, :, i)); end
            Gst(:, :, seed) = eye(3);
            start = Gst;

            s = median(max(imageSizes(:, 1:2), [], 2)); % typical image size
            [B, sig] = obj.Model.basis(obj.PriorSigma, s);

            % The same subset of the matches in every run
            for e = 1:numel(pairs)
                M = size(pairs(e).Ui, 1);
                if M <= obj.MaxMatches, continue, end
                idx = obj.randomSubset(M, obj.MaxMatches, pairs(e).i, pairs(e).j);
                pairs(e).Ui = pairs(e).Ui(idx, :);
                pairs(e).Uj = pairs(e).Uj(idx, :);
            end

            obs = obj.buildObservations(pairs);
            info = struct('cost', 0, 'rmse0', 0, 'rmse', 0, 'iters', 0, 'order', seed, 'numResiduals', numel(obs.a));
            if isempty(obs.a), return, end

            % Image order: seed, then most matches to the adjusted set
            order = obj.addOrder(pairs, N, seed);
            if obj.Model.NumParams < 8, Gst = obj.chainPairFits(Gst, pairs, order); end
            everything = true(1, numel(obs.a));
            [~, info.rmse0] = obj.costOf(Gst, obs, everything, obj.Huber);

            % Joint adjustment over all connected images
            inSet = false(1, N); inSet(order) = true;
            sel = inSet(obs.a) & inSet(obs.b);
            [Gst, info.iters] = obj.runLM(Gst, obs, sel, inSet, seed, B, sig, obj.Huber, obj.Lambda, ...
                obj.MaxIters, obj.FunctionTolerance);

            Gst(:, :, ~inSet) = start(:, :, ~inSet);
            Gst(:, :, seed) = eye(3);
            [info.cost, info.rmse] = obj.costOf(Gst, obs, everything, obj.Huber);
            info.order = order;
            for i = 1:N, Gst(:, :, i) = obj.normalizeH(Gst(:, :, i)); end
        end
    end

    methods (Access = private)
        function [Gst, it, lambda] = runLM(obj, Gst, obs, sel, inSet, seed, B, sig, delta, lambda, maxIters, tol)
            %RUNLM Levenberg-Marquardt minimization of the robust transfer error.
            %
            % Syntax
            %   [Gst, it, lambda] = obj.runLM(Gst, obs, sel, inSet, seed, B, sig, delta, ...
            %       lambda, maxIters, tol)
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
            %
            % Outputs
            %   Gst    - Refined homographies.
            %   it     - Number of LM iterations run.
            %   lambda - Final LM damping.

            arguments
                obj (1, 1)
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
            end

            P = size(B, 3);
            free = find(inSet); free(free == seed) = [];
            it = 0;
            if isempty(free) || ~any(sel), return; end

            col = zeros(1, size(Gst, 3)); col(free) = 1:numel(free);
            nPar = P * numel(free);
            sub = obj.selectObs(obs, sel);

            cost = obj.evaluate(Gst, sub, delta);
            [A, g] = obj.normalEquations(Gst, sub, col, B, sig, delta, nPar);

            while it < maxIters
                it = it + 1;
                accepted = false;

                while ~accepted
                    [phi, isSolved] = autopanostitch.adjustment.NormalEquations.solve(A, repmat(lambda, nPar, 1), g);

                    if ~isSolved
                        lambda = lambda * 10;
                        if lambda > 1e10, return; end
                        continue
                    end

                    Gtry = obj.applyUpdate(Gst, free, phi, B, sig);
                    costTry = obj.evaluate(Gtry, sub, delta);

                    if costTry < cost
                        accepted = true;
                        relDec = (cost - costTry) / max(cost, eps);
                        Gst = Gtry; cost = costTry;
                        lambda = max(lambda / 10, 1e-12);

                        if relDec < tol
                            return
                        end

                        [A, g] = obj.normalEquations(Gst, sub, col, B, sig, delta, nPar);
                    else
                        lambda = lambda * 10;

                        if lambda > 1e10
                            return
                        end

                    end

                end

            end

        end

        function Gst = applyUpdate(obj, Gst, free, phi, B, sig)
            %APPLYUPDATE Apply one LM step to the free homographies.
            %
            % Syntax
            %   Gst = obj.applyUpdate(Gst, free, phi, B, sig)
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
                obj (1, 1)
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
                Gst(:, :, free(t)) = obj.normalizeH(Gst(:, :, free(t)) * (eye(3) + D));
            end

        end

        function [cost, rn] = evaluate(obj, Gst, sub, delta)
            %EVALUATE Huber cost (Eq. 16) of residuals r = u_a - Pi(G_a^-1 G_b u_b).
            %
            % Syntax
            %   [cost, rn] = obj.evaluate(Gst, sub, delta)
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
                obj (1, 1)
                Gst (3, 3, :) double
                sub (1, 1) struct
                delta (1, 1) double {mustBePositive}
            end

            [~, ~, res] = obj.transfer(Gst, sub);
            rn = sqrt(sum(res .^ 2, 1));
            h = rn .^ 2;
            out = rn >= delta;
            h(out) = 2 * delta * rn(out) - delta ^ 2;
            cost = sum(h);
        end

        function [A, g] = normalEquations(obj, Gst, sub, col, B, sig, delta, nPar)
            %NORMALEQUATIONS Gauss-Newton matrix and gradient of the robust cost.
            %
            % Syntax
            %   [A, g] = obj.normalEquations(Gst, sub, col, B, sig, delta, nPar)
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
            %
            % Outputs
            %   A - NPar x nPar matrix J'WJ, sparse for many images.
            %   g - NPar x 1 vector J'Wr.

            arguments
                obj (1, 1)
                Gst (3, 3, :) double
                sub (1, 1) struct
                col (1, :) double {mustBeInteger, mustBeNonnegative}
                B (3, 3, :) double
                sig (1, :) double
                delta (1, 1) double {mustBePositive}
                nPar (1, 1) double {mustBeInteger, mustBeNonnegative}
            end

            [x, proj, res, M9] = obj.transfer(Gst, sub);
            R = sub.R; P = size(B, 3);
            rn = sqrt(sum(res .^ 2, 1));
            om = ones(1, R); out = rn >= delta; om(out) = delta ./ rn(out);
            wt = om';                                      % Rx1 IRLS weights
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
            if n + 1 < obj.SparseFrom, A = full(A); end % faster for few images; the seed has no parameters
        end

        function [cost, rmse] = costOf(obj, Gst, obs, sel, delta)
            %COSTOF Huber cost and RMSE of a subset of the observations.
            %
            % Syntax
            %   [cost, rmse] = obj.costOf(Gst, obs, sel, delta)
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
                obj (1, 1)
                Gst (3, 3, :) double
                obs (1, 1) struct
                sel (1, :) logical
                delta (1, 1) double {mustBePositive}
            end

            sub = obj.selectObs(obs, sel);
            [cost, rn] = obj.evaluate(Gst, sub, delta);
            rmse = sqrt(mean(rn .^ 2));
        end

        function Gst = chainPairFits(obj, Gst, pairs, order)
            %CHAINPAIRFITS Start values from fits of the model to single pairs.
            %
            % Syntax
            %   Gst = obj.chainPairFits(Gst, pairs, order)
            %
            % Inputs
            %   Gst   - 3-by-3-by-N homographies.
            %   pairs - Struct array, see LinkGeometry.
            %   order - Connected images in the order they are added.
            %
            % Outputs
            %   Gst - Homographies chained along the pair with the most points.

            arguments
                obj (1, 1)
                Gst (3, 3, :) double
                pairs (1, :) struct
                order (1, :) double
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
                    Gst(:, :, pair.i) = Gst(:, :, pair.j) * obj.Model.fitPoints(double(pair.Ui), double(pair.Uj));
                else
                    Gst(:, :, pair.j) = Gst(:, :, pair.i) * obj.Model.fitPoints(double(pair.Uj), double(pair.Ui));
                end

            end
        end
    end

    methods (Static, Access = private)
        function sub = selectObs(obs, sel)
            %SELECTOBS Selected observations, sorted and grouped by directed image pair.
            %
            % Syntax
            %   sub = obj.selectObs(obs, sel)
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
            [gid, o] = sort(gid'); idx = idx(o); %#ok<TRSRT>
            sub.ua = obs.ua(:, idx); sub.ub = obs.ub(:, idx);
            sub.ga = key(:, 1)'; sub.gb = key(:, 2)'; sub.gid = gid;
            sub.R = numel(idx); sub.nG = size(key, 1);
            cnt = accumarray(gid(:), 1, [sub.nG, 1])';
            sub.last = cumsum(cnt); sub.first = sub.last - cnt + 1;   % rows of each group
        end

        function [x, proj, res, M9] = transfer(Gst, sub)
            %TRANSFER Map source points into the residual images.
            %
            % Syntax
            %   [x, proj, res, M9] = obj.transfer(Gst, sub)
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

        function obs = buildObservations(pairs)
            %BUILDOBSERVATIONS One observation per match: the error in image i.
            %
            % Syntax
            %   obs = obj.buildObservations(pairs)
            %
            % Inputs
            %   pairs - Struct array, see LinkGeometry.
            %
            % Outputs
            %   obs - Struct with the fields a, b (1-by-M images), ua (2-by-M measured
            %         points) and ub (3-by-M points that are projected).

            arguments
                pairs (1, :) struct
            end

            count = arrayfun(@(p) size(p.Ui, 1), pairs);
            ub = double(vertcat(zeros(0, 2), pairs.Uj))';
            obs = struct('a', repelem([pairs.i], count), 'b', repelem([pairs.j], count), ...
                'ua', double(vertcat(zeros(0, 2), pairs.Ui))', 'ub', [ub; ones(1, size(ub, 2))]);
        end

        function order = addOrder(pairs, N, seed)
            %ADDORDER Order in which images join the adjustment.
            %
            % Syntax
            %   order = obj.addOrder(pairs, N, seed)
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

        function H = normalizeH(H)
            %NORMALIZEH Scale a homography so that H(3,3) = 1.
            %
            % Syntax
            %   H = obj.normalizeH(H)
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
            %   idx = obj.randomSubset(M, count, imgI, imgJ)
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
    end
end

classdef RotatingAdjuster < autopanostitch.adjustment.BundleAdjuster
    %ROTATINGADJUSTER Bundle adjustment of cameras that turn on the spot.
    %
    % Syntax
    %   adjuster = autopanostitch.adjustment.RotatingAdjuster(settings, detectFlat)
    %
    % Description
    %   Adds the images one at a time, best match first, and adjusts all cameras after
    %   each one, as in the paper. A camera that moves along a flat scene shows as a
    %   focal length that runs away; FlatAdjuster then takes over.
    %
    % Inputs
    %   settings   - Settings group Adjustment.
    %   detectFlat - true: look for flat scans (default false).
    %
    % See also: autopanostitch.adjustment.BundleAdjuster, autopanostitch.adjustment.FlatAdjuster

    properties
        % true: follow the paper in every detail; kept for comparisons
        PaperExact (1, 1) logical = false
        % Iterations after each added image
        MaxItersPerStep (1, 1) double {mustBePositive} = 10
        % Flat scan: smallest ratio of focal length and image size
        PlanarFocalRatio (1, 1) double {mustBePositive} = 4
        % Flat scan: largest angle between two viewing directions in degrees
        PlanarMaxSpanDeg (1, 1) double {mustBePositive} = 60
    end

    properties (SetAccess = private)
        DetectFlat (1, 1) logical = false
        Flat
    end

    methods
        function obj = RotatingAdjuster(settings, detectFlat)
            arguments
                settings (1, 1) autopanostitch.settings.Adjustment = autopanostitch.settings.Adjustment()
                detectFlat (1, 1) logical = false
            end

            obj.Settings = settings;
            obj.DetectFlat = detectFlat;
            obj.Flat = autopanostitch.adjustment.FlatAdjuster(settings, "auto");
        end

        function obj = withLog(obj, log)
            %WITHLOG The same adjuster with another log, also for flat scans.
            %
            % Syntax
            %   obj = obj.withLog(log)
            %
            % Inputs
            %   log - MessageLog object.
            %
            % Outputs
            %   obj - Adjuster that writes to the log.

            arguments
                obj (1, 1)
                log (1, 1) autopanostitch.utils.MessageLog
            end

            obj.Log = log;
            obj.Flat = obj.Flat.withLog(log);
        end

        function [cameras, seed] = adjust(obj, links, keypoints, imageSizes)
            %ADJUST Cameras of one panorama, see BundleAdjuster.
            %
            % Syntax
            %   [cameras, seed] = obj.adjust(links, keypoints, imageSizes)
            %
            % Inputs
            %   links      - ImagePair array with indices into keypoints.
            %   keypoints  - 1-by-N cell array of K-by-2 points.
            %   imageSizes - N-by-3 sizes [height width channels].
            %
            % Outputs
            %   cameras - 1-by-N Camera array.
            %   seed    - Reference image: the best connected one.

            arguments
                obj (1, 1)
                links (1, :) autopanostitch.matching.ImagePair
                keypoints (1, :) cell
                imageSizes (:, 3) double {mustBeFinite}
            end

            N = numel(keypoints);
            options = obj.Settings;
            pairs = autopanostitch.adjustment.LinkGeometry.pointPairs(links, keypoints);
            [seed, counts] = obj.bestConnected(pairs, N);
            initializer = autopanostitch.adjustment.CameraInitializer(options, obj.Log);
            cameras = initializer.initialize(pairs, imageSizes, seed);
            startFocal = cameras(seed).F;
            detect = obj.DetectFlat;
            edges = obj.buildEdges(pairs, options.MaxMatches);
            counts(min(counts, options.MaxMatches) < 4) = 0; % too few matches for a camera

            optimizer = autopanostitch.adjustment.CameraOptimizer();
            optimizer.Lambda = options.Lambda;
            optimizer.OneDirection = options.OneDirection;
            optimizer.PaperExact = obj.PaperExact;
            optimizer.SparseFrom = obj.SparseFrom;
            stepSigma = options.HuberSigma;
            if obj.PaperExact, stepSigma = Inf; end

            % ---- Add the images one at a time ----
            initialized = false(N, 1);
            initialized(seed) = true;

            if options.Verbose
                obj.Log.add('\n=== Incremental Bundle Adjustment (Brown-Lowe) ===\n');
                obj.Log.add('Step 1/%d: Initialized seed camera %d (f=%.1f px)\n', N, seed, startFocal);
            end

            for step = 2:N
                % The image with the strongest single link to the images added so far
                [bestCount, index] = max(counts .* (~initialized & initialized'), [], 'all');

                if bestCount == 0
                    if options.Verbose
                        obj.Log.add('Warning: No more images with matches to add (added %d/%d)\n', step - 1, N);
                    end

                    break
                end

                [k, bestMatch] = ind2sub([N, N], index);
                cameras(k) = obj.addCamera(cameras, k, bestMatch, find(initialized), pairs, edges);
                initialized(k) = true;
                [cameras, rmse, iterations] = optimizer.refine(cameras, find(initialized), seed, edges, ...
                    min(obj.MaxItersPerStep, options.MaxIterations), stepSigma);

                if options.Verbose
                    obj.Log.add('Step %d/%d: Added camera %d (best match to %d: %d pairs)  RMSE %.3f px, %d LM iters\n', ...
                        step, N, k, bestMatch, bestCount, rmse, iterations);
                end

                % The focal length of a camera that moves along a flat scene runs away
                focal = median([cameras(initialized).F]);

                if detect && step >= 3 && focal > 2 * startFocal
                    message = sprintf('Early switch to PLANAR (translating camera): f grew %.0f -> %.0f px,', startFocal, focal);
                    [cameras, isFlat, isTried] = obj.tryFlatScene(cameras, find(initialized), message, pairs, imageSizes, seed);
                    if isFlat, return, end
                    detect = ~isTried;
                end
            end

            % ---- Final adjustment of all cameras ----
            added = find(initialized);
            if isscalar(added), return, end
            [cameras, rmse, iterations] = optimizer.refine(cameras, added, seed, edges, ...
                options.MaxIterations, options.HuberSigma);

            if obj.PaperExact
                % Without a fixed camera, turn the seed back to the world axes
                Rs = cameras(seed).R;

                for c = added'
                    cameras(c).R = autopanostitch.utils.Rotation.nearest(cameras(c).R * Rs.');
                end
            end

            obj.Log.add('Final bundle adjustment RMSE: %.3f pixels (%d LM iters)\n', rmse, iterations);
            focals = [cameras(added).F];
            obj.Log.add('Focal lengths: mean=%.1f px, std=%.1f px, range=[%.1f, %.1f]\n', ...
                mean(focals), std(focals), min(focals), max(focals));

            if detect
                cameras = obj.tryFlatScene(cameras, added, 'Final solution looks planar (translating camera):', ...
                    pairs, imageSizes, seed);
            end
        end
    end

    methods (Access = private)
        function camera = addCamera(obj, cameras, k, bestMatch, initialized, pairs, edges)
            %ADDCAMERA Start values of a new camera.
            %
            % Syntax
            %   camera = obj.addCamera(cameras, k, bestMatch, initialized, pairs, edges)
            %
            % Inputs
            %   cameras     - 1-by-N Camera array.
            %   k           - New image.
            %   bestMatch   - Added image with the most matches to it.
            %   initialized - Images added so far.
            %   pairs       - Struct array, see LinkGeometry.
            %   edges       - Struct array from buildEdges.
            %
            % Outputs
            %   camera - Camera object.

            arguments
                obj (1, 1)
                cameras (1, :) autopanostitch.rendering.Camera
                k (1, 1) double {mustBeInteger, mustBePositive}
                bestMatch (1, 1) double {mustBeInteger, mustBePositive}
                initialized (1, :) double {mustBeInteger, mustBePositive}
                pairs (1, :) struct
                edges (1, :) struct
            end

            camera = cameras(k);
            best = cameras(bestMatch);
            R = [];
            if obj.PaperExact, R = best.R; end % paper: same rotation as the best match

            % The new camera's rays use its own initial f here; f is copied from the
            % best match only afterwards. Copying it first changes how far f drifts on
            % translating scans, which the planar detection relies on.
            if isempty(R), R = obj.rotationFromRays(edges, k, initialized, cameras); end

            if isempty(R)
                R = best.R;
                H = camera.K \ autopanostitch.adjustment.LinkGeometry.homography(pairs, k, bestMatch) * best.K;
                if all(isfinite(H(:))), R = autopanostitch.utils.Rotation.nearest(H) * best.R; end
            end

            camera = autopanostitch.rendering.Camera(best.F, camera.Cx, camera.Cy, R);
        end

        function [cameras, isFlat, isTried] = tryFlatScene(obj, cameras, added, message, pairs, imageSizes, seed)
            %TRYFLATSCENE Fit a flat scene if the cameras look like one.
            %
            % Syntax
            %   [cameras, isFlat, isTried] = obj.tryFlatScene(cameras, added, message, pairs, imageSizes, seed)
            %
            % Inputs
            %   cameras    - 1-by-N Camera array.
            %   added      - Images added so far.
            %   message    - Start of the message that announces the attempt.
            %   pairs      - Struct array, see LinkGeometry.
            %   imageSizes - N-by-3 image sizes.
            %   seed       - Reference image.
            %
            % Outputs
            %   cameras - Cameras of the flat scene, or the input if it doesn't fit.
            %   isFlat  - true: the flat scene fits.
            %   isTried - true: the cameras looked like a flat scan.

            arguments
                obj (1, 1)
                cameras (1, :) autopanostitch.rendering.Camera
                added (1, :) double {mustBeInteger, mustBePositive}
                message (1, :) char
                pairs (1, :) struct
                imageSizes (:, 3) double {mustBeFinite}
                seed (1, 1) double {mustBeInteger, mustBePositive}
            end

            focalRatio = median([cameras(added).F]) / median(max(imageSizes(added, 1:2), [], 2));
            viewAxes = cell2mat(arrayfun(@(c) c.R(3, :)', cameras(added), 'UniformOutput', false)); % viewing directions
            span = max(acosd(min(max(viewAxes' * viewAxes, -1), 1)), [], 'all');
            isTried = focalRatio > obj.PlanarFocalRatio && span < obj.PlanarMaxSpanDeg;
            isFlat = false;
            if ~isTried, return, end

            obj.Log.add('%s f/size = %.1f (per-image FOV %.1f deg), span %.1f deg.\n', ...
                message, focalRatio, 2 * atand(0.5 / focalRatio), span);
            flatAdjuster = obj.Flat;
            flatAdjuster.SparseFrom = obj.SparseFrom;
            [flat, isFlat] = flatAdjuster.adjustPairs(pairs, imageSizes, seed);

            if isFlat
                cameras = flat;
            else
                obj.Log.add('Keeping the rotation model.\n');
            end
        end

        function Rnew = rotationFromRays(obj, edges, newCam, nbrs, cams)
            %ROTATIONFROMRAYS Rotation of a new camera from its matched rays.
            %
            % Syntax
            %   Rnew = obj.rotationFromRays(edges, newCam, nbrs, cams)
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
                obj (1, 1)
                edges (1, :) struct
                newCam (1, 1) double {mustBeInteger, mustBePositive}
                nbrs (1, :) double {mustBeInteger, mustBePositive}
                cams (1, :) autopanostitch.rendering.Camera
            end

            B = zeros(3); nTot = 0;
            cn = cams(newCam);
            for j = nbrs(:).'
                e = obj.findEdge(edges, newCam, j);
                if isempty(e), continue; end
                if edges(e).i == newCam
                    Un = edges(e).Ui; Ur = edges(e).Uj;
                else
                    Un = edges(e).Uj; Ur = edges(e).Ui;
                end
                if size(Un, 2) < 3, continue; end
                cr = cams(j);
                rn = [(Un(1, :) - cn.Cx) / cn.F; (Un(2, :) - cn.Cy) / cn.F; ones(1, size(Un, 2))];
                rr = [(Ur(1, :) - cr.Cx) / cr.F; (Ur(2, :) - cr.Cy) / cr.F; ones(1, size(Ur, 2))];
                rn = rn ./ vecnorm(rn);
                rw = cr.R.' * (rr ./ vecnorm(rr));                 % rays in world frame
                B = B + rn * rw.';
                nTot = nTot + size(Un, 2);
            end
            if nTot < 3 || ~all(isfinite(B(:))), Rnew = []; return; end
            Rnew = autopanostitch.utils.Rotation.nearest(B);
        end
    end

    methods (Static, Access = private)
        function edges = buildEdges(pairs, maxMatches)
            %BUILDEDGES Matched points of every image pair, capped per pair.
            %
            % Syntax
            %   edges = obj.buildEdges(pairs, maxMatches)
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
            %   e = obj.findEdge(edges, a, b)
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
    end
end

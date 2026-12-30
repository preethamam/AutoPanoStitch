classdef FlatAdjuster < autopanostitch.adjustment.BundleAdjuster
    %FLATADJUSTER Bundle adjustment of flat scenes with one homography per image.
    %
    % Syntax
    %   adjuster = autopanostitch.adjustment.FlatAdjuster(settings, motion)
    %
    % Description
    %   A model that gives a degenerate panorama is replaced by the next simpler one.
    %   With "auto", all four motions are fitted and the Bayesian information
    %   criterion (BIC) chooses.
    %
    % Inputs
    %   settings - Settings group Adjustment.
    %   motion   - "auto" | "planarPerspective" | "planarSkew" | "planar" | "translation".
    %
    % See also: autopanostitch.adjustment.BundleAdjuster, autopanostitch.adjustment.MotionModel

    properties (SetAccess = immutable)
        Motion (1, 1) string
    end

    methods
        function obj = FlatAdjuster(settings, motion)
            arguments
                settings (1, 1) autopanostitch.settings.Adjustment = autopanostitch.settings.Adjustment()
                motion (1, 1) string {mustBeMember(motion, ["auto", "planarPerspective", "planarSkew", ...
                    "planar", "translation"])} = "auto"
            end

            obj.Settings = settings;
            obj.Motion = motion;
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

            pairs = autopanostitch.adjustment.LinkGeometry.pointPairs(links, keypoints);
            seed = obj.bestConnected(pairs, numel(keypoints));
            cameras = obj.adjustPairs(pairs, imageSizes, seed);
        end

        function [cameras, isSane] = adjustPairs(obj, pairs, imageSizes, seed)
            %ADJUSTPAIRS Fit the flat motion to matched points.
            %
            % Syntax
            %   [cameras, isSane] = obj.adjustPairs(pairs, imageSizes, seed)
            %
            % Inputs
            %   pairs      - Struct array, see LinkGeometry.
            %   imageSizes - N-by-3 image sizes.
            %   seed       - Reference image, whose homography is the identity.
            %
            % Outputs
            %   cameras - 1-by-N Camera array with PlaneHomography.
            %   isSane  - false: the images don't fit the motion.

            arguments
                obj (1, 1)
                pairs (1, :) struct
                imageSizes (:, 3) double {mustBeFinite}
                seed (1, 1) double {mustBeInteger, mustBePositive}
            end

            initializer = autopanostitch.adjustment.CameraInitializer(obj.Settings, obj.Log);
            [start, toSeed] = initializer.initialize(pairs, imageSizes, seed);

            if obj.Motion == "auto"
                cameras = obj.chooseByBic(start, toSeed, pairs, imageSizes, seed);
                isSane = obj.isSane(cameras, imageSizes);
                return
            end

            models = autopanostitch.adjustment.MotionModel.simplerThan(obj.Motion);

            for k = 1:numel(models)
                [cameras, info] = obj.fit(models{k}, start, toSeed, pairs, imageSizes, seed);
                obj.Log.add('Flat scene bundle adjustment (%s): RMSE %.3f pixels (%d LM iters)\n', ...
                    models{k}.Name, info.rmse, info.iters);
                isSane = obj.isSane(cameras, imageSizes);
                if isSane, return, end
                if k < numel(models), obj.Log.add('Trying the simpler %s model.\n', models{k + 1}.Name); end
            end

            warning('autopanostitch:FlatAdjuster:Fit', ...
                'The images do not fit the camera motion "%s" well. The panorama may be distorted.', obj.Motion);
        end
    end

    methods (Access = private)
        function cameras = chooseByBic(obj, start, toSeed, pairs, imageSizes, seed)
            %CHOOSEBYBIC Fit all flat motions and keep the simplest good one.
            %
            % Syntax
            %   cameras = obj.chooseByBic(start, toSeed, pairs, imageSizes, seed)
            %
            % Inputs
            %   start      - 1-by-N Camera array from CameraInitializer.
            %   toSeed     - 3-by-3-by-N homographies from each image to the seed image.
            %   pairs      - Struct array, see LinkGeometry.
            %   imageSizes - N-by-3 image sizes.
            %   seed       - Reference image, whose homography is the identity.
            %
            % Outputs
            %   cameras - Cameras of the chosen motion.

            arguments
                obj (1, 1)
                start (1, :) autopanostitch.rendering.Camera
                toSeed (3, 3, :) double
                pairs (1, :) struct
                imageSizes (:, 3) double
                seed (1, 1) double
            end

            minSigma = 0.5;       % keypoint noise in pixels
            minDifference = 10;   % smaller BIC differences are ties
            models = flip(autopanostitch.adjustment.MotionModel.simplerThan("planarPerspective", true)); % simplest first
            candidates = cell(1, numel(models));
            cost = zeros(1, numel(models));

            for k = 1:numel(models)
                [candidates{k}, info] = obj.fit(models{k}, start, toSeed, pairs, imageSizes, seed);
                cost(k) = info.cost;
            end

            numParams = cellfun(@(m) m.NumParams, models); % per image
            n = 2 * info.numResiduals;                     % x and y of every measured point
            sigma = max(minSigma, sqrt(cost(end) / n));
            bic = cost / sigma ^ 2 + numParams * (numel(info.order) - 1) * log(n);
            best = find(bic - min(bic) < minDifference, 1);
            if isempty(best), best = numel(models); end    % no usable score: homography

            cameras = candidates{best};
            names = string(cellfun(@(m) m.Name, models, 'UniformOutput', false));
            obj.Log.add('Flat motion chosen by BIC: %s (above the lowest BIC: %s).\n', cameras(1).FlatMotion, ...
                strjoin(compose('%s %.0f', names(:), bic(:) - min(bic)), ', '));
        end

        function [cameras, info] = fit(obj, model, cameras, toSeed, pairs, imageSizes, seed)
            %FIT Adjust the homographies of one motion model.
            %
            % Syntax
            %   [cameras, info] = obj.fit(model, cameras, toSeed, pairs, imageSizes, seed)
            %
            % Inputs
            %   model      - MotionModel object.
            %   cameras    - 1-by-N Camera array from CameraInitializer.
            %   toSeed     - 3-by-3-by-N homographies from each image to the seed image.
            %   pairs      - Struct array, see LinkGeometry.
            %   imageSizes - N-by-3 image sizes.
            %   seed       - Reference image, whose homography is the identity.
            %
            % Outputs
            %   cameras - Cameras with PlaneHomography.
            %   info    - Struct from HomographyOptimizer.

            arguments
                obj (1, 1)
                model (1, 1) autopanostitch.adjustment.MotionModel
                cameras (1, :) autopanostitch.rendering.Camera
                toSeed (3, 3, :) double
                pairs (1, :) struct
                imageSizes (:, 3) double
                seed (1, 1) double
            end

            optimizer = autopanostitch.adjustment.HomographyOptimizer(model);
            optimizer.Huber = obj.Settings.HuberSigma;
            optimizer.MaxIters = obj.Settings.MaxIterations;
            optimizer.MaxMatches = obj.Settings.MaxMatches;
            optimizer.SparseFrom = obj.SparseFrom;
            [G, info] = optimizer.refine(pairs, imageSizes, seed, toSeed);

            for k = 1:numel(cameras)
                cameras(k).PlaneHomography = G(:, :, k);
                cameras(k).IsPlanar = true;
                cameras(k).FlatMotion = model.FlatMotion;
            end

            if obj.Settings.Verbose
                obj.Log.add('Flat scene (%s): RMSE %.4f px at the start, %.4f px after %d iterations\n', ...
                    model.Name, info.rmse0, info.rmse, info.iters);
            end
        end

        function ok = isSane(obj, cameras, imageSizes)
            %ISSANE Check that a planar solution is not degenerate.
            %
            % Syntax
            %   ok = obj.isSane(cameras, imageSizes)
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
                obj (1, 1)
                cameras (1, :) autopanostitch.rendering.Camera
                imageSizes (:, :) double {mustBeFinite}
            end

            ok = true; bad = [];
            for k = 1:numel(cameras)
                H = cameras(k).PlaneHomography;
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
                obj.Log.add(['Planar solution rejected: degenerate homographies for image(s) %s ', ...
                    '(weak link between image groups, or not a flat scene).\n'], mat2str(bad));
            end
        end
    end
end

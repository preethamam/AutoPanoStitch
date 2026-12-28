classdef CameraInitializer
    %CAMERAINITIALIZER Start values of the cameras from the homographies.
    %
    % Syntax
    %   initializer = autopanostitch.adjustment.CameraInitializer(settings, log)
    %   [cameras, toSeed] = initializer.initialize(pairs, imageSizes, seed)
    %
    % Inputs
    %   settings - Settings group Adjustment; uses FocalMethod and VerboseInit.
    %   log      - MessageLog object.
    %
    % See also: autopanostitch.adjustment.BundleAdjuster

    properties
        Settings (1, 1) autopanostitch.settings.Adjustment = autopanostitch.settings.Adjustment()
        Log (1, 1) autopanostitch.utils.MessageLog = autopanostitch.utils.MessageLog()
    end

    methods
        function obj = CameraInitializer(settings, log)
            arguments
                settings (1, 1) autopanostitch.settings.Adjustment
                log (1, 1) autopanostitch.utils.MessageLog
            end

            obj.Settings = settings;
            obj.Log = log;
        end

        function [cameras, toSeed] = initialize(obj, pairs, imageSizes, seed)
            %INITIALIZE Common focal length, and rotations along the strongest links.
            %
            % Syntax
            %   [cameras, toSeed] = obj.initialize(pairs, imageSizes, seed)
            %
            % Inputs
            %   pairs      - Struct array, see LinkGeometry.
            %   imageSizes - N-by-3 sizes [height width channels].
            %   seed       - Image whose rotation is the identity.
            %
            % Outputs
            %   cameras - 1-by-N Camera array.
            %   toSeed  - 3-by-3-by-N homographies from each image to the seed image.

            arguments
                obj (1, 1)
                pairs (1, :) struct
                imageSizes (:, 3) double {mustBeFinite}
                seed (1, 1) double {mustBeInteger, mustBePositive}
            end

            estimator = autopanostitch.adjustment.FocalEstimator.create(obj.Settings.FocalMethod);
            f = estimator.estimate(pairs, imageSizes);
            label = estimator.Label;

            if isnan(f)
                f = median(0.8 * max(imageSizes, [], 2));
                label = 'Cannot estimate the focal length from the image pairs. Using max(h,w) x 0.8 | f used';
            end

            obj.Log.add('%s: %.4f pixels\n', label, f);
            cameras = autopanostitch.rendering.Camera.empty(1, 0);

            for i = 1:size(imageSizes, 1)
                cameras(i) = autopanostitch.rendering.Camera(f, imageSizes(i, 2) / 2, imageSizes(i, 1) / 2);
            end

            [cameras, toSeed] = obj.chainFromSeed(cameras, pairs, imageSizes, seed);
            if obj.Settings.VerboseInit, obj.reportRotations(cameras, pairs, imageSizes); end
        end
    end

    methods (Access = private)
        function [cameras, toSeed] = chainFromSeed(obj, cameras, pairs, imageSizes, seed)
            %CHAINFROMSEED Rotations and homographies along the maximum spanning tree.
            %
            % Syntax
            %   [cameras, toSeed] = obj.chainFromSeed(cameras, pairs, imageSizes, seed)
            %
            % Inputs
            %   cameras    - 1-by-N Camera array with the focal length.
            %   pairs      - Struct array, see LinkGeometry.
            %   imageSizes - N-by-3 sizes [height width channels].
            %   seed       - Image whose rotation is the identity.
            %
            % Outputs
            %   cameras - The cameras with their rotations.
            %   toSeed  - 3-by-3-by-N homographies from each image to the seed image.

            arguments
                obj (1, 1)
                cameras (1, :) autopanostitch.rendering.Camera
                pairs (1, :) struct
                imageSizes (:, 3) double
                seed (1, 1) double
            end

            N = numel(cameras);
            toSeed = repmat(eye(3), 1, 1, N);
            counts = accumarray([[pairs.i]', [pairs.j]'], arrayfun(@(p) size(p.Ui, 1), pairs)', [N, N]);
            tree = obj.maximumSpanningTree(counts) > 0;
            visited = false(1, N);
            visited(seed) = true;
            queue = seed;

            while ~isempty(queue)
                i = queue(1); queue(1) = [];

                for j = find(tree(i, :) & ~visited)
                    H = autopanostitch.adjustment.LinkGeometry.homography(pairs, i, j); % image j to image i
                    turn = obj.relativeRotation(H, imageSizes(i, :), imageSizes(j, :), cameras(j).F);
                    cameras(j).R = autopanostitch.utils.Rotation.nearest(turn' * cameras(i).R);
                    H = toSeed(:, :, i) * H;
                    toSeed(:, :, j) = H / H(3, 3);
                    visited(j) = true;
                    queue(end + 1) = j; %#ok<AGROW>
                end
            end
        end

        function reportRotations(obj, cameras, pairs, imageSizes)
            %REPORTROTATIONS Print the starting rotations and how well the pairs agree.
            %
            % Syntax
            %   obj.reportRotations(cameras, pairs, imageSizes)
            %
            % Inputs
            %   cameras    - 1-by-N struct array with the fields R and f.
            %   pairs      - Struct array of image pairs, see initializeCameraMatrices.
            %   imageSizes - N-by-3 array [height width channels].

            arguments
                obj (1, 1)
                cameras (1, :) autopanostitch.rendering.Camera
                pairs (1, :) struct
                imageSizes (:, 3) double
            end

            angleOf = @(R) acosd(max(-1, min(1, (trace(R) - 1) / 2)));

            errors = arrayfun(@(p) angleOf((cameras(p.i).R * cameras(p.j).R')' * ...
                obj.relativeRotation(p.H, imageSizes(p.i, :), imageSizes(p.j, :), cameras(p.i).F)), pairs);
            obj.Log.add('Init rotation consistency: mean=%.2f°, median=%.2f°, max=%.2f°\n', ...
                mean(errors), median(errors), max(errors));

            for i = 1:numel(cameras)
                obj.Log.add('Cam %2d  |  det(R)=%.3f  |  angle=%7.2f°\n', i, det(cameras(i).R), angleOf(cameras(i).R));
            end

        end
    end

    methods (Static, Access = private)
        function tree = maximumSpanningTree(G)
            %MAXIMUMSPANNINGTREE Kruskal maximum spanning tree from match counts.
            %
            % Syntax
            %   tree = obj.maximumSpanningTree(G)
            %
            % Description
            %   Returns an undirected graph adjacency matrix `tree` (N-by-N) representing the
            %   maximum spanning tree computed from the input weight matrix G. Higher weights
            %   are preferred.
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

        function R = relativeRotation(H, sizeI, sizeJ, f)
            %RELATIVEROTATION Rotation between two cameras from their homography.
            %
            % Syntax
            %   R = obj.relativeRotation(H, sizeI, sizeJ, f)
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

            Hc = autopanostitch.adjustment.LinkGeometry.centered(H, sizeI, sizeJ);
            Hc = Hc / (sign(det(Hc)) * nthroot(abs(det(Hc)) + eps, 3));
            K = diag([f, f, 1]);
            R = autopanostitch.utils.Rotation.nearest(K \ Hc * K);
        end
    end
end

classdef BundleAdjusterTest < SyntheticTestCase
    %BUNDLEADJUSTERTEST Tests of the camera parameters.

    properties (TestParameter)
        angles = struct('sweep', 0:12:60, 'fullTurn', 0:20:340)
        motion = {'rotating', 'translation', 'planar', 'planarSkew', 'planarPerspective'}
        flatMotion = {'translation', 'planar', 'planarSkew', 'planarPerspective'}
        % PaperExact and OneDirection
        variant = struct('default', [false false], 'paper', [true false], 'oneDirection', [false true])
    end

    methods (TestMethodSetup)
        function fixRandomNumbers(~)
            % The same random points in every run
            rng(3);
        end
    end

    methods (Test)
        function testRotatingCamera(testCase, angles)
            % Focal length and rotations of a sweep and a full turn
            [truth, sizes, keypoints, links] = testCase.rotatingScene(angles, 900, [600 800], 0.3);
            [cameras, seed] = testCase.adjuster().adjust(links, keypoints, sizes);
            testCase.verifyEqual([cameras.F], [truth.F], 'RelTol', 0.01);
            testCase.verifyFalse(cameras(1).IsPlanar);

            for k = 1:numel(truth)
                turn = cameras(k).R * cameras(seed).R' * (truth(k).R * truth(seed).R')';
                testCase.verifyLessThan(acosd(min(1, (trace(turn) - 1) / 2)), 0.5);
            end
        end

        function testPaperVariant(testCase)
            % The variant that follows the paper in every detail
            [truth, sizes, keypoints, links] = testCase.rotatingScene(0:12:48, 900, [600 800], 0.3);
            adjuster = autopanostitch.adjustment.RotatingAdjuster(autopanostitch.settings.Adjustment(), false);
            adjuster.PaperExact = true;
            cameras = adjuster.adjust(links, keypoints, sizes);
            testCase.verifyEqual([cameras.F], [truth.F], 'RelTol', 0.03);
        end

        function testFlatScene(testCase)
            % A camera that moves along a plane is detected, and so is its motion
            points = [3500 * rand(7000, 1), 600 * rand(7000, 1)];
            keypoints = cell(1, 10); seen = zeros(10, 7000);

            for i = 1:10
                p = points - [300 * (i - 1), 0];
                visible = p(:, 1) >= 1 & p(:, 1) <= 800;
                seen(i, visible) = 1:nnz(visible);
                keypoints{i} = p(visible, :) + 0.3 * randn(nnz(visible), 2);
            end

            i = [1:9, 1:8]; j = [2:10, 3:10];
            matches = arrayfun(@(a, b) seen([a b], seen(a, :) & seen(b, :))', i, j, 'UniformOutput', false);
            links = autopanostitch.matching.ImagePair.fromLists(i, j, matches);
            for k = 1:numel(links), links(k).H = [1 0 300 * (j(k) - i(k)); 0 1 0; 0 0 1]; end

            cameras = testCase.adjuster().adjust(links, keypoints, repmat([600 800 3], 10, 1));
            testCase.verifyTrue(cameras(1).IsPlanar);
            testCase.verifyEqual(cameras(1).FlatMotion, "translation");
            shift = cameras(1).PlaneHomography \ cameras(10).PlaneHomography;
            testCase.verifyEqual(shift(1:2, 3) / shift(3, 3), [2700; 0], 'AbsTol', 2);
        end

        function testSparseCameras(testCase, variant)
            % The sparse and the full equations of turned cameras have the same solution
            [truth, start, links] = testCase.gridScene('rotating', 6, 5, 0.3);
            [full, rmse] = testCase.refineGrid(start, links, Inf, variant);
            sparse = testCase.refineGrid(start, links, 1, variant);
            testCase.verifyLessThan(rmse, 0.6);
            testCase.verifyEqual([full.F], truth.f, 'RelTol', 0.01);
            testCase.verifyEqual([sparse.F], [full.F], 'RelTol', 1e-8 + 1e-5 * variant(1));
            % The paper does not fix the first camera: only the rotations between the cameras are defined,
            % and rounding changes them more
            testCase.verifyEqual(pagemtimes(cat(3, sparse.R), sparse(1).R'), ...
                pagemtimes(cat(3, full.R), full(1).R'), 'AbsTol', 1e-8 + 1e-5 * variant(1));
        end

        function testSparseHomographies(testCase, flatMotion)
            % The same for every flat motion, each on images that moved like that
            [truth, start, links] = testCase.gridScene(flatMotion, 6, 5, 0.3);
            optimizer = testCase.optimizerOf(flatMotion);
            optimizer.SparseFrom = Inf;
            full = optimizer.refine(links, start.sizes, 1, start.G);
            optimizer.SparseFrom = 1;
            sparse = optimizer.refine(links, start.sizes, 1, start.G);
            testCase.verifyLessThan(testCase.neighborError(full, truth.G, links), 2);
            testCase.verifyLessThan(testCase.cornerError(sparse, full), 1e-5);
        end

        function testEveryCameraMotion(testCase, motion)
            % The whole adjustment finds every camera motion, given or detected, with both kinds of equations
            [truth, ~, points] = testCase.gridScene(motion, 6, 5, 0.3);
            [links, keypoints] = testCase.imageLinks(truth, points, motion);

            for setting = [string(motion), "auto"]
                settings = testCase.quietSettings();
                settings.Panorama.CameraMotion = setting;
                adjuster = autopanostitch.adjustment.BundleAdjuster.create(settings, autopanostitch.utils.MessageLog());
                adjuster.SparseFrom = Inf;
                full = adjuster.adjust(links, keypoints, truth.sizes);
                adjuster.SparseFrom = 1;
                sparse = adjuster.adjust(links, keypoints, truth.sizes);
                testCase.verifyEqual(full(1).IsPlanar, ~strcmp(motion, 'rotating'), setting);

                if full(1).IsPlanar
                    testCase.verifyEqual([full(1).FlatMotion, sparse(1).FlatMotion], string({motion, motion}), setting);
                    testCase.verifyLessThan(testCase.neighborError(cat(3, full.PlaneHomography), truth.G, points), ...
                        2, setting);
                    testCase.verifyLessThan(testCase.cornerError(cat(3, sparse.PlaneHomography), ...
                        cat(3, full.PlaneHomography)), 1e-4, setting);
                else
                    testCase.verifyEqual([full.F], truth.f, 'RelTol', 0.01, setting);
                    testCase.verifyEqual([sparse.F], [full.F], 'RelTol', 1e-6, setting);
                    testCase.verifyEqual(cat(3, sparse.R), cat(3, full.R), 'AbsTol', 1e-6, setting);
                end
            end
        end

        function testManyCameras(testCase)
            % Many turned cameras, which are adjusted with sparse equations
            [columns, rows] = testCase.largeGrid();
            [truth, start, links] = testCase.gridScene('rotating', columns, rows);
            sparseFrom = autopanostitch.adjustment.NormalEquations.SparseFrom;
            cameras = testCase.refineGrid(start, links, sparseFrom, [false false]);
            testCase.verifyEqual([cameras.F], truth.f, 'RelTol', 1e-4);
            testCase.verifyEqual(pagemtimes(cat(3, cameras.R), cameras(1).R'), ...
                pagemtimes(truth.R, truth.R(:, :, 1)'), 'AbsTol', 1e-4);
        end

        function testManyHomographies(testCase, flatMotion)
            % Flat scenes of many images, which are adjusted with sparse equations
            [columns, rows] = testCase.largeGrid();
            [truth, start, links] = testCase.gridScene(flatMotion, columns, rows, 0.01);
            G = testCase.optimizerOf(flatMotion).refine(links, start.sizes, 1, start.G);
            testCase.verifyLessThan(testCase.neighborError(G, truth.G, links), 0.1);
        end

        function testStraightening(testCase)
            % Tilted cameras of a sweep are turned upright
            cameras = testCase.rotatingScene(-40:20:40, 900, [600 800]);
            tilt = [1 0 0; 0 cosd(12) -sind(12); 0 sind(12) cosd(12)];
            for k = 1:numel(cameras), cameras(k).R = cameras(k).R * tilt; end
            panorama = autopanostitch.Panorama();
            panorama.Cameras = cameras;
            straight = autopanostitch.straightening.Straightener(autopanostitch.settings.Straightening(), ...
                autopanostitch.utils.MessageLog()).straighten(panorama);
            down = cell2mat(arrayfun(@(c) c.R(2, :)', straight.Cameras, 'UniformOutput', false));
            testCase.verifyEqual(down, repmat([0; 1; 0], 1, 5), 'AbsTol', 1e-6);
        end
    end

    methods (Access = private)
        function [cameras, rmse] = refineGrid(~, start, links, sparseFrom, variant)
            % Adjust all cameras of a grid together; variant: [PaperExact OneDirection]
            N = numel(start.f);
            cameras = repmat(autopanostitch.rendering.Camera(), 1, N);

            for k = 1:N % arrayfun is slow for thousands of objects
                cameras(k) = autopanostitch.rendering.Camera(start.f(k), 400, 300, start.R(:, :, k));
            end

            edges = links;

            for k = 1:numel(edges)
                edges(k).Ui = links(k).Ui'; edges(k).Uj = links(k).Uj';
            end

            optimizer = autopanostitch.adjustment.CameraOptimizer();
            optimizer.FunctionTolerance = 1e-6;
            optimizer.SparseFrom = sparseFrom;
            optimizer.PaperExact = variant(1);
            optimizer.OneDirection = variant(2);
            [cameras, rmse] = optimizer.refine(cameras, 1:N, 1, edges, 50, 2);
        end

        function adjuster = adjuster(testCase)
            % Adjuster with the default settings and without messages
            adjuster = autopanostitch.adjustment.BundleAdjuster.create(testCase.quietSettings(), autopanostitch.utils.MessageLog());
        end
    end

    methods (Static, Access = private)
        function [columns, rows] = largeGrid()
            % Size of the grid with many images: 1040, or that of the environment variable
            % AUTOPANOSTITCH_GRID, for example 100x100. More than 10,000 images take minutes to hours
            value = getenv('AUTOPANOSTITCH_GRID');
            if isempty(value), value = '40x26'; end
            number = sscanf(value, '%dx%d');
            columns = number(1); rows = number(2);
        end

        function optimizer = optimizerOf(motion)
            % Optimizer for a flat camera motion
            models = autopanostitch.adjustment.MotionModel.simplerThan(motion, true);
            optimizer = autopanostitch.adjustment.HomographyOptimizer(models{1});
        end

        function distance = cornerError(G, expected)
            % Largest distance between the corners of the images after mapping them with two homographies
            corners = [1 800 800 1; 1 1 600 600; 1 1 1 1];
            a = pagemtimes(G, corners); b = pagemtimes(expected, corners);
            distance = max(vecnorm(a(1:2, :, :) ./ a(3, :, :) - b(1:2, :, :) ./ b(3, :, :)), [], 'all');
        end

        function distance = neighborError(G, expected, links)
            % The same for the homographies between linked images. Errors of the points add up over many
            % images, so the outer images of a large scene can be far off, although the fit is correct
            between = @(G) cell2mat(reshape(arrayfun(@(l) G(:, :, l.i) \ G(:, :, l.j), links, ...
                'UniformOutput', false), 1, 1, []));
            distance = BundleAdjusterTest.cornerError(between(G), between(expected));
        end

        function [links, keypoints] = imageLinks(truth, points, motion)
            % Matches and keypoints as the feature matching returns them
            keypoints = repmat({zeros(0, 2)}, 1, numel(truth.f));
            links = repmat(autopanostitch.matching.ImagePair(), 1, numel(points));
            K = [2000 0 400; 0 2000 300; 0 0 1];

            for k = 1:numel(points)
                p = points(k); count = (1:size(p.Ui, 1))';
                links(k).I = p.i; links(k).J = p.j;
                links(k).Matches = [size(keypoints{p.i}, 1) + count, size(keypoints{p.j}, 1) + count];
                keypoints{p.i} = [keypoints{p.i}; p.Ui]; keypoints{p.j} = [keypoints{p.j}; p.Uj];
                H = truth.G(:, :, p.i) \ truth.G(:, :, p.j);
                if strcmp(motion, 'rotating'), H = K * truth.R(:, :, p.i) * truth.R(:, :, p.j)' / K; end
                links(k).H = H / H(3, 3);
            end
        end
    end
end

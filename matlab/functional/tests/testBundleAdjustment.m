function tests = testBundleAdjustment
    %TESTBUNDLEADJUSTMENT Tests of the camera parameters.
    tests = functiontests(localfunctions);
end

function setup(testCase)
    % The same random points in every run
    rng(3);
    testCase.TestData.input = defaultInput();
end

function testRotatingCamera(testCase)
    % Focal length and rotations of a sweep and a full turn
    for angles = {0:12:60, 0:20:340}
        [truth, sizes, keypoints, links] = syntheticScene(angles{1}, 900, [600 800], 0.3);
        [cameras, seed] = bundleAdjustmentRKfFast(testCase.TestData.input, links, keypoints, sizes);
        verifyEqual(testCase, [cameras.f], [truth.f], 'RelTol', 0.01);
        verifyFalse(testCase, cameras(1).isPlanar);

        for k = 1:numel(truth)
            turn = cameras(k).R * cameras(seed).R' * (truth(k).R * truth(seed).R')';
            verifyLessThan(testCase, acosd(min(1, (trace(turn) - 1) / 2)), 0.5);
        end

    end

end

function testPaperVariant(testCase)
    % The variant that follows the paper in every detail
    [truth, sizes, keypoints, links] = syntheticScene(0:12:48, 900, [600 800], 0.3);
    cameras = bundleAdjustmentRKfFast(testCase.TestData.input, links, keypoints, sizes, PaperExact = true);
    verifyEqual(testCase, [cameras.f], [truth.f], 'RelTol', 0.03);
end

function testFlatScene(testCase)
    % A camera that moves along a plane is detected, and so is its motion
    sizes = repmat([600 800 3], 10, 1);
    points = [3500 * rand(7000, 1), 600 * rand(7000, 1)];
    keypoints = cell(1, 10); seen = zeros(10, 7000);

    for i = 1:10
        p = points - [300 * (i - 1), 0];
        visible = p(:, 1) >= 1 & p(:, 1) <= 800;
        seen(i, visible) = 1:nnz(visible);
        keypoints{i} = p(visible, :) + 0.3 * randn(nnz(visible), 2);
    end

    links = struct('i', {}, 'j', {}, 'matches', {}, 'H', {});

    for pair = [1:9, 1:8; 2:10, 3:10]
        both = seen(pair(1), :) > 0 & seen(pair(2), :) > 0;
        links(end + 1) = struct('i', pair(1), 'j', pair(2), 'matches', seen(pair, both)', ...
            'H', [1 0 300 * diff(pair); 0 1 0; 0 0 1]); %#ok<AGROW>
    end

    cameras = bundleAdjustmentRKfFast(testCase.TestData.input, links, keypoints, sizes);
    verifyTrue(testCase, cameras(1).isPlanar);
    verifyEqual(testCase, cameras(1).flatMotion, 'translation');
    shift = cameras(1).H2refined \ cameras(10).H2refined;
    verifyEqual(testCase, shift(1:2, 3) / shift(3, 3), [2700; 0], 'AbsTol', 2);
end

function testSparseRotatingCameras(testCase)
    % The sparse and the full equations of turned cameras have the same solution, in all variants
    [truth, start, links] = syntheticGrid('rotating', 6, 5, 0.3);

    for variant = {[false false], [true false], [false true]} % PaperExact, OneDirection
        [full, rmse] = refineGrid(start, links, Inf, variant{1});
        sparse = refineGrid(start, links, 1, variant{1});
        verifyLessThan(testCase, rmse, 0.6);
        verifyEqual(testCase, [full.f], truth.f, 'RelTol', 0.01);
        verifyEqual(testCase, [sparse.f], [full.f], 'RelTol', 1e-8 + 1e-5 * variant{1}(1));
        % The paper does not fix the first camera: only the rotations between the cameras are defined,
        % and rounding changes them more
        verifyEqual(testCase, pagemtimes(cat(3, sparse.R), sparse(1).R'), ...
            pagemtimes(cat(3, full.R), full(1).R'), 'AbsTol', 1e-8 + 1e-5 * variant{1}(1));
    end

end

function testSparseFlatMotions(testCase)
    % The same for every flat motion, each on images that moved like that
    for motion = flatMotions()
        [truth, start, links] = syntheticGrid(motion{1}, 6, 5, 0.3);
        G0 = reshape(num2cell(start.G, [1 2]), 1, []); model = modelOf(motion{1});
        full = bundleAdjustmentHFast(links, start.sizes, 1, G0, Model = model, SparseFrom = Inf);
        sparse = bundleAdjustmentHFast(links, start.sizes, 1, G0, Model = model, SparseFrom = 1);
        verifyLessThan(testCase, neighborError(cat(3, full{:}), truth.G, links), 2, motion{1});
        verifyLessThan(testCase, cornerError(cat(3, sparse{:}), cat(3, full{:})), 1e-5, motion{1});
    end

end

function testEveryCameraMotion(testCase)
    % The whole adjustment finds every camera motion, given or detected, with both kinds of equations
    for motion = [{'rotating'}, flatMotions()]
        [truth, ~, points] = syntheticGrid(motion{1}, 6, 5, 0.3);
        [links, keypoints] = imageLinks(truth, points, motion{1});

        for setting = [motion, {'auto'}]
            name = [motion{1}, ' as ', setting{1}];
            full = bundleAdjustmentRKfFast(testCase.TestData.input, links, keypoints, truth.sizes, ...
                CameraMotion = setting{1}, SparseFrom = Inf);
            sparse = bundleAdjustmentRKfFast(testCase.TestData.input, links, keypoints, truth.sizes, ...
                CameraMotion = setting{1}, SparseFrom = 1);
            verifyEqual(testCase, full(1).isPlanar, ~strcmp(motion{1}, 'rotating'), name);

            if full(1).isPlanar
                verifyEqual(testCase, full(1).flatMotion, motion{1}, name);
                verifyEqual(testCase, sparse(1).flatMotion, motion{1}, name);
                verifyLessThan(testCase, neighborError(cat(3, full.H2refined), truth.G, links), 2, name);
                verifyLessThan(testCase, cornerError(cat(3, sparse.H2refined), cat(3, full.H2refined)), 1e-4, name);
            else
                verifyEqual(testCase, [full.f], truth.f, 'RelTol', 0.01, name);
                verifyEqual(testCase, [sparse.f], [full.f], 'RelTol', 1e-6, name);
                verifyEqual(testCase, cat(3, sparse.R), cat(3, full.R), 'AbsTol', 1e-6, name);
            end

        end

    end

end

function testManyImages(testCase)
    % Many images of every camera motion, which are adjusted with sparse equations
    [columns, rows] = largeGrid();
    [truth, start, links] = syntheticGrid('rotating', columns, rows);
    cameras = refineGrid(start, links, 1000, [false false]);
    verifyEqual(testCase, [cameras.f], truth.f, 'RelTol', 1e-4);
    verifyEqual(testCase, pagemtimes(cat(3, cameras.R), cameras(1).R'), ...
        pagemtimes(truth.R, truth.R(:, :, 1)'), 'AbsTol', 1e-4);

    for motion = flatMotions()
        [truth, start, links] = syntheticGrid(motion{1}, columns, rows, 0.01);
        G = bundleAdjustmentHFast(links, start.sizes, 1, reshape(num2cell(start.G, [1 2]), 1, []), ...
            Model = modelOf(motion{1}));
        verifyLessThan(testCase, neighborError(cat(3, G{:}), truth.G, links), 0.1, motion{1});
    end

end

function [columns, rows] = largeGrid()
    % Size of the grid with many images: 1040, or that of the environment variable
    % AUTOPANOSTITCH_GRID, for example 100x100. More than 10,000 images take minutes to hours
    value = getenv('AUTOPANOSTITCH_GRID');
    if isempty(value), value = '40x26'; end
    number = sscanf(value, '%dx%d');
    columns = number(1); rows = number(2);
end

function motions = flatMotions()
    % All values of cameraMotion for flat scenes
    motions = {'translation', 'planar', 'planarSkew', 'planarPerspective'};
end

function model = modelOf(motion)
    % Model of bundleAdjustmentHFast for a camera motion
    models = {'translation', 'similarity', 'affine', 'projective'};
    model = models{strcmp(flatMotions(), motion)};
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
    between = @(G) cell2mat(reshape(arrayfun(@(l) G(:, :, l.i) \ G(:, :, l.j), links, 'UniformOutput', false), 1, 1, []));
    distance = cornerError(between(G), between(expected));
end

function [links, keypoints] = imageLinks(truth, points, motion)
    % Matches and keypoints as the feature matching returns them
    keypoints = repmat({zeros(0, 2)}, 1, numel(truth.f));
    links = struct('i', {}, 'j', {}, 'matches', {}, 'H', {});
    K = [2000 0 400; 0 2000 300; 0 0 1];

    for p = points
        count = (1:size(p.Ui, 1))';
        matches = [size(keypoints{p.i}, 1) + count, size(keypoints{p.j}, 1) + count];
        keypoints{p.i} = [keypoints{p.i}; p.Ui]; keypoints{p.j} = [keypoints{p.j}; p.Uj];
        H = truth.G(:, :, p.i) \ truth.G(:, :, p.j);
        if strcmp(motion, 'rotating'), H = K * truth.R(:, :, p.i) * truth.R(:, :, p.j)' / K; end
        links(end + 1) = struct('i', p.i, 'j', p.j, 'matches', matches, 'H', H / H(3, 3)); %#ok<AGROW>
    end

end

function [cameras, rmse] = refineGrid(start, links, sparseFrom, variant)
    % Adjust all cameras of a grid together; variant: [PaperExact OneDirection]
    N = numel(start.f);
    cameras = repmat(struct('f', 0, 'cx', 400, 'cy', 300, 'K', [], 'R', []), 1, N);

    for k = 1:N
        cameras(k).f = start.f(k);
        cameras(k).K = intrinsicMatrix(start.f(k), 400, 300);
        cameras(k).R = start.R(:, :, k);
    end

    edges = links;

    for k = 1:numel(edges)
        edges(k).Ui = links(k).Ui'; edges(k).Uj = links(k).Uj';
    end

    opts = struct('PaperExact', variant(1), 'PriorSigmaF', [], 'OneDirection', variant(2), 'Lambda0', 1e-3, ...
        'FunctionTolerance', 1e-6, 'SparseFrom', sparseFrom);
    [cameras, rmse] = refineCameras(cameras, 1:N, 1, edges, opts, 50, 2);
end

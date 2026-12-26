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

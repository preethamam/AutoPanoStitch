classdef BundleAdjusterTest < SyntheticTestCase
    %BUNDLEADJUSTERTEST Tests of the camera parameters.

    properties (TestParameter)
        angles = struct('sweep', 0:12:60, 'fullTurn', 0:20:340)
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
        function adjuster = adjuster(testCase)
            % Adjuster with the default settings and without messages
            adjuster = autopanostitch.adjustment.BundleAdjuster.create(testCase.quietSettings(), autopanostitch.utils.MessageLog());
        end
    end
end

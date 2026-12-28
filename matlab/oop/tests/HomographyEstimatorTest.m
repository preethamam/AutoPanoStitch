classdef HomographyEstimatorTest < SyntheticTestCase
    %HOMOGRAPHYESTIMATORTEST Tests of RANSAC, MLESAC and the library function.

    properties (TestParameter)
        estimator = {'RansacEstimator', 'MlesacEstimator', 'LibraryEstimator'}
        model = struct( ...
            'translation', [1 0 40; 0 1 -25; 0 0 1], ...
            'rigid', [cosd(10), -sind(10), 40; sind(10), cosd(10), -25; 0 0 1], ...
            'similarity', [1.2 * cosd(10), -1.2 * sind(10), 40; 1.2 * sind(10), 1.2 * cosd(10), -25; 0 0 1], ...
            'affine', [1.1 0.1 40; -0.05 0.9 -25; 0 0 1], ...
            'projective', [1.1 0.1 40; -0.05 0.9 -25; 1e-4 -5e-5 1])
        name = {'translation', 'rigid', 'similarity', 'affine', 'projective'}
    end

    methods (Test, ParameterCombination = 'sequential')
        function testRansac(testCase, model, name)
            % 30% of the matches are wrong
            testCase.checkModel('RansacEstimator', model, name);
        end

        function testMlesac(testCase, model, name)
            % 30% of the matches are wrong
            testCase.checkModel('MlesacEstimator', model, name);
        end
    end

    methods (Test)
        function testLibrary(testCase)
            % The library function finds a homography
            testCase.checkModel('LibraryEstimator', [1.1 0.1 40; -0.05 0.9 -25; 1e-4 -5e-5 1], 'projective');
        end

        function testRigidKeepsScale(testCase)
            % A rigid transform has scale 1, even if the points of image 2 are 1% larger
            rng(4);
            first = 600 * rand(200, 2);
            second = (1.01 * [cosd(10), -sind(10); sind(10), cosd(10)] * first' + [40; -25])';
            settings = autopanostitch.settings.Verification();
            settings.MaxDistance = 2; settings.MaxTrials = 2000;

            for className = ["RansacEstimator", "MlesacEstimator"]
                fit = feval("autopanostitch.verification." + className, settings, 'rigid');
                [H, inliers, isFound] = fit.estimate(first, second, RandStream('twister', 'Seed', 1));
                testCase.verifyTrue(isFound);
                testCase.verifyEqual(H(1:2, 1:2)' * H(1:2, 1:2), eye(2), 'AbsTol', 1e-12);
                testCase.verifyLessThan(nnz(inliers), 150); % points far from the center don't fit
            end

        end

        function testManyPoints(testCase, estimator)
            % More than 46,000 matches must not end the search after the first sample
            rng(3);
            n = 50000;
            first = 600 * rand(n, 2);
            p = [1.1 0.1 40; -0.05 0.9 -25; 1e-4 -5e-5 1] * [first'; ones(1, n)];
            second = (p(1:2, :) ./ p(3, :))' + 0.2 * randn(n, 2);
            second(1:0.3 * n, :) = 600 * rand(0.3 * n, 2);
            fit = feval("autopanostitch.verification." + estimator);

            for seed = 1:20
                [~, inliers] = fit.estimate(first, second, RandStream('twister', 'Seed', seed));
                testCase.verifyGreaterThan(nnz(inliers), 0.68 * n);
            end

        end

        function testNoModel(testCase, estimator)
            % Random points have no common homography with many inliers
            rng(2);
            fit = feval("autopanostitch.verification." + estimator);
            [~, inliers] = fit.estimate(600 * rand(60, 2), 600 * rand(60, 2), RandStream('twister', 'Seed', 1));
            testCase.verifyLessThan(nnz(inliers), 20);
        end
    end

    methods (Access = private)
        function checkModel(testCase, estimator, truth, name)
            % Estimate a known transform and compare the image corners
            rng(2);
            settings = autopanostitch.settings.Verification();
            settings.MaxDistance = 2; settings.MaxTrials = 2000;
            first = 600 * rand(200, 2);
            p = truth * [first'; ones(1, 200)];
            second = (p(1:2, :) ./ p(3, :))' + 0.2 * randn(200, 2);
            second(1:60, :) = 600 * rand(60, 2);
            fit = feval("autopanostitch.verification." + estimator, settings, name);
            [H, inliers, isFound] = fit.estimate(first, second, RandStream('twister', 'Seed', 1));
            testCase.verifyTrue(isFound);
            corners = [1 600 600 1; 1 1 600 600; 1 1 1 1];
            p = truth * corners; q = H * corners;
            testCase.verifyEqual(q(1:2, :) ./ q(3, :), p(1:2, :) ./ p(3, :), 'AbsTol', 1);
            testCase.verifyGreaterThan(nnz(inliers(61:end)), 130);
        end
    end
end

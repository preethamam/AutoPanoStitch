classdef FeatureMatcherTest < SyntheticTestCase
    %FEATUREMATCHERTEST Tests of the feature matching.

    properties
        % Two sets of descriptors that share their first 300 features
        First
        Second
    end

    properties (TestParameter)
        search = {'pca2nn', 'kdtree', 'subsetpdist2'}
        partSize = struct('automatic', [], 'small', 50000)
    end

    methods (TestClassSetup)
        function startWorkers(testCase)
            % A small pool starts much faster than one with all workers
            testCase.openPool();
        end
    end

    methods (TestMethodSetup)
        function createDescriptors(testCase)
            % The same random numbers in every test
            rng(1);
            testCase.First = single(rand(800, 64));
            testCase.Second = [testCase.First(1:300, :) + 0.02 * randn(300, 64, 'single'); rand(500, 64, 'single')];
        end
    end

    methods (Test)
        function testGpuEqualsExhaustive(testCase, partSize)
            % The GPU gives the matches of matchFeatures, also when computed in parts
            testCase.assumeGreaterThan(gpuDeviceCount, 0);
            matcher = autopanostitch.matching.GpuMatcher(testCase.matchingSettings());
            matcher.PartSize = partSize;
            expected = testCase.expectedMatches();
            testCase.verifyEqual(testCase.matchBoth(matcher), expected);
            testCase.verifyGreaterThan(size(expected, 1), 250);
        end

        function testSwitchPositions(testCase)
            % Library and own code agree with the exhaustive search. A random pair at the
            % limit of the ratio test may be accepted by only one of them
            settings = testCase.quietSettings();
            settings.Matching = testCase.matchingSettings();
            settings.Matching.UseGPU = false;

            for useMATLAB = [true, false]
                settings.Matching.UseMATLAB = useMATLAB;
                matcher = autopanostitch.matching.FeatureMatcher.create(settings);
                matches = testCase.matchBoth(matcher);
                testCase.verifyLessThanOrEqual(size(setxor(matches, testCase.expectedMatches(), 'rows'), 1), 1);
                testCase.verifyTrue(all(ismember([1:300; 1:300]', matches, 'rows')));
            end
        end

        function testOwnSearches(testCase, search)
            % All searches find most of the shared features and no wrong pairs
            settings = testCase.matchingSettings();
            settings.Method = 'Approximate';
            settings.NearestNeighbor = search;
            settings.MaxRatio = 0.6;
            matches = testCase.matchBoth(autopanostitch.matching.OwnMatcher(settings));
            testCase.verifyGreaterThan(size(matches, 1), 250);
            testCase.verifyGreaterThan(mean(matches(:, 1) == matches(:, 2)), 0.99);
        end

        function testKDTree(testCase)
            % The search stops early, but finds nearly all matches of the exact search
            testCase.First = randn(4000, 128, 'single');
            testCase.Second = [testCase.First(2000:-1:1, :) + 0.2 * randn(2000, 128, 'single'); randn(2000, 128, 'single')];
            settings = testCase.matchingSettings();
            settings.Threshold = 100; settings.MaxRatio = 0.6;
            settings.Method = 'Exhaustive';
            exact = testCase.matchBoth(autopanostitch.matching.OwnMatcher(settings));
            settings.Method = 'Approximate';
            settings.NearestNeighbor = 'kdtree';
            matches = testCase.matchBoth(autopanostitch.matching.OwnMatcher(settings));
            testCase.verifyGreaterThan(size(exact, 1), 1900);
            testCase.verifyGreaterThan(mean(ismember(exact, matches, 'rows')), 0.9);
            testCase.verifyGreaterThan(mean(ismember(matches, exact, 'rows')), 0.95);
        end

        function testBinaryFeatures(testCase)
            % The compiled Hamming search agrees with matchFeatures
            bits = randi([0 255], 400, 64, 'uint8');
            other = [bits(1:200, :); randi([0 255], 300, 64, 'uint8')];
            other(1:200, 1:4) = randi([0 255], 200, 4, 'uint8');
            testCase.First = binaryFeatures(bits); testCase.Second = binaryFeatures(other);
            settings = testCase.matchingSettings();
            matches = testCase.matchBoth(autopanostitch.matching.OwnMatcher(settings));
            testCase.verifyEqual(matches, testCase.expectedMatches());
            testCase.verifyEqual(matches, [1:200; 1:200]');
        end

        function testUnique(testCase)
            % No feature is used twice
            settings = testCase.matchingSettings();
            settings.MaxRatio = 1; settings.Threshold = 100;
            testCase.Second = [testCase.Second; testCase.Second(1:50, :) + 0.05];
            matches = testCase.matchBoth(autopanostitch.matching.OwnMatcher(settings));
            testCase.verifyEqual(numel(unique(matches(:, 1))), size(matches, 1));
            testCase.verifyEqual(numel(unique(matches(:, 2))), size(matches, 1));
        end

        function testGlobalMatching(testCase)
            % The search over all images finds the shared features
            testCase.assumeTrue(exist('flannKnnMex', 'file') == 3, 'flannKnnMex is not compiled for this system.');
            settings = testCase.quietSettings();
            settings.Matching.Pairwise = false;
            matches = testCase.matchBoth(autopanostitch.matching.FeatureMatcher.create(settings));
            testCase.verifyGreaterThan(size(matches, 1), 250);
            testCase.verifyGreaterThan(mean(matches(:, 1) == matches(:, 2)), 0.99);
        end
    end

    methods (Test)
        function testHammingThreads(testCase)
            % The fast search (3 threads for the largest size) finds the same neighbors as the simple one
            stream = RandStream('twister', 'Seed', 1);
            A = randi(stream, [0 255], 4000, 33, 'uint8'); B = randi(stream, [0 255], 2500, 33, 'uint8');

            for sizes = [4000 1 4000 0; 2500 2500 1 2500]
                first = cell(1, 3); second = cell(1, 3);
                [first{:}] = hammingExhaustiveMex(A(1:sizes(1), :), B(1:sizes(2), :));
                [second{:}] = hammingParallelMex(A(1:sizes(1), :), B(1:sizes(2), :));
                testCase.verifyEqual(second, first);
            end

        end

        function testMissingNeighbors(testCase)
            % Global matching: hashing finds fewer than K neighbors, or there are fewer features
            testCase.assumeTrue(exist('flannKnnMex', 'file') == 3, 'flannKnnMex is not compiled for this system.');
            settings = testCase.quietSettings();
            settings.Matching.Pairwise = false;
            settings.Matching.K = 10;
            settings.Matching.Threshold = 10; % for binary features
            bits = randi([0 255], 60, 32, 'uint8');

            for count = [1 3 60]

                for features = {binaryFeatures(bits(1:count, :)), testCase.First(1:count, :)}

                    for bruteForce = [false true]
                        settings.Matching.BruteForce = bruteForce;
                        [testCase.First, testCase.Second] = deal(features{1});
                        matches = testCase.matchBoth(autopanostitch.matching.FeatureMatcher.create(settings));
                        testCase.verifyTrue(all(matches >= 1 & matches <= count, 'all'));
                    end

                    testCase.createDescriptors();
                end

            end
        end
    end

    methods (Access = private)
        function settings = matchingSettings(~)
            % Settings of the comparisons with matchFeatures
            settings = autopanostitch.settings.Matching();
            settings.Pairwise = true;
            settings.Method = 'Exhaustive';
            settings.Threshold = 10;
            settings.MaxRatio = 0.7;
        end

        function matches = matchBoth(testCase, matcher)
            % Match the two images and sort the matches
            images = testCase.imagesFrom({zeros(0, 2), zeros(0, 2)}, {testCase.First, testCase.Second}, [100 100]);
            matches = sortrows(double(matcher.match(images).Matches));
        end

        function matches = expectedMatches(testCase)
            % Matches of matchFeatures with the same settings
            matches = sortrows(double(matchFeatures(testCase.First, testCase.Second, ...
                'Method', 'Exhaustive', 'MatchThreshold', 10, 'MaxRatio', 0.7, 'Unique', true)));
        end
    end
end

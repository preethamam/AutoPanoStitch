function tests = testMatching
    %TESTMATCHING Tests of the feature matching.
    tests = functiontests(localfunctions);
end

function setupOnce(testCase)
    % Two sets of descriptors that share 300 features
    rng(1);
    first = single(rand(800, 64));
    second = [first(1:300, :) + 0.02 * randn(300, 64, 'single'); rand(500, 64, 'single')];
    testCase.TestData.descriptors = {first, second};
end

function testGPUEqualsExhaustive(testCase)
    % The GPU gives the matches of matchFeatures, also when computed in parts
    assumeGreaterThan(testCase, gpuDeviceCount, 0);
    d = testCase.TestData.descriptors;
    expected = double(matchFeatures(d{:}, 'Method', 'Exhaustive', 'MatchThreshold', 10, 'MaxRatio', 0.7));

    for partSize = {[], 50000}
        matches = matchFeaturesGPU(d, 1, 2, 'MatchThreshold', 10, 'MaxRatio', 0.7, 'PartSize', partSize{1});
        verifyEqual(testCase, sortrows(matches{1}), sortrows(expected));
    end

    verifyGreaterThan(testCase, size(expected, 1), 250);
end

function testGPUWithoutMatches(testCase)
    % Images without features or matches give K-by-2 results with K = 0
    assumeGreaterThan(testCase, gpuDeviceCount, 0);
    matches = matchFeaturesGPU({zeros(0, 64, 'single'), testCase.TestData.descriptors{1}}, 1, 2);
    verifySize(testCase, matches{1}, [0 2]);
end

function testScratchFindsTruePairs(testCase)
    % All searches find most of the shared features and no wrong pairs
    d = testCase.TestData.descriptors;

    for method = ["pca2nn", "kdtree", "subsetpdist2"]
        matches = double(matchFeaturesScratch(d{:}, 'Method', 'Approximate', 'ApproxFloatNNMethod', method, 'MatchThreshold', 10));
        verifyGreaterThan(testCase, size(matches, 1), 250, method);
        verifyGreaterThan(testCase, mean(matches(:, 1) == matches(:, 2)), 0.99, method);
    end

end

function testScratchIsUnique(testCase)
    % With Unique = true, no feature is used twice
    d = testCase.TestData.descriptors;
    matches = matchFeaturesScratch(d{1}, [d{2}; d{2}(1:50, :) + 0.05], 'MaxRatio', 1, 'MatchThreshold', 100);
    verifyEqual(testCase, numel(unique(matches(:, 1))), size(matches, 1));
    verifyEqual(testCase, numel(unique(matches(:, 2))), size(matches, 1));
end

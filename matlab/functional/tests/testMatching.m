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

function testHammingThreads(testCase)
    % The fast search (3 threads for the largest size) finds the same neighbors as the simple one
    stream = RandStream('twister', 'Seed', 1);
    A = randi(stream, [0 255], 4000, 33, 'uint8'); B = randi(stream, [0 255], 2500, 33, 'uint8');

    for sizes = [4000 1 4000 0; 2500 2500 1 2500]
        first = cell(1, 3); second = cell(1, 3);
        [first{:}] = nearest2HammingExhaustiveMEX(A(1:sizes(1), :), B(1:sizes(2), :));
        [second{:}] = nearest2HammingExhaustiveOMPMEX(A(1:sizes(1), :), B(1:sizes(2), :));
        verifyEqual(testCase, second, first);
    end

end

function testKDTree(testCase)
    % The search stops early, but finds nearly all matches of the exact search
    stream = RandStream('twister', 'Seed', 1);
    first = randn(stream, 4000, 128, 'single');
    second = [first(2000:-1:1, :) + 0.2 * randn(stream, 2000, 128, 'single'); randn(stream, 2000, 128, 'single')];
    options = {'MatchThreshold', 100, 'Method'};
    exact = matchFeaturesScratch(first, second, options{:}, 'Exhaustive');
    matches = matchFeaturesScratch(first, second, options{:}, 'Approximate', 'ApproxFloatNNMethod', 'kdtree');
    verifyGreaterThan(testCase, size(exact, 1), 1900);
    verifyGreaterThan(testCase, mean(ismember(exact, matches, 'rows')), 0.9);
    verifyGreaterThan(testCase, mean(ismember(matches, exact, 'rows')), 0.95);
end

function testFewFeatures(testCase)
    % Images with 0, 1 or 2 features stop neither the matching nor the linking
    stream = RandStream('twister', 'Seed', 1);
    descriptors = rand(stream, 300, 128, 'single'); points = 700 * rand(stream, 300, 2);
    counts = [300 300 2 1 0 1 300 300 300]; % more images than candidates per image
    images = struct('image', zeros(800, 'uint8'), 'size', [800 800 3], ...
        'keypoints', arrayfun(@(n) points(1:n, :), counts, 'UniformOutput', false), ...
        'descriptors', arrayfun(@(n) descriptors(1:n, :), counts, 'UniformOutput', false));
    input = defaultInput();
    input.matching.pairwise = true;
    settings = {true, true, 'Exhaustive', ''; true, false, 'Exhaustive', ''; true, false, 'Approximate', ''; ...
        false, false, 'Exhaustive', ''; false, false, 'Approximate', 'pca2nn'; ...
        false, false, 'Approximate', 'kdtree'; false, false, 'Approximate', 'subsetpdist2'};

    for k = 1:size(settings, 1)
        [input.matching.useMATLAB, input.matching.useGPU, input.matching.method, input.matching.nearestNeighbor] = settings{k, :};
        pairs = featureMatchingPairwise(input, images);
        [~, links, components] = evalc('imageMatching(input, images, pairs)');
        verifyTrue(testCase, all(ismember([links.i, links.j], find(counts == 300))));
        verifyNumElements(testCase, components, numel(counts));
    end

    if hasGlobalMatching()
        pairs = featureMatchingGlobal(input, images);
        [~, ~, components] = evalc('imageMatching(input, images, pairs)');
        verifyNumElements(testCase, components, numel(counts));
    end
end

function testMissingNeighbors(testCase)
    % Global matching: hashing finds fewer than k neighbors, or there are fewer features
    assumeTrue(testCase, hasGlobalMatching(), 'Global matching needs its MEX function and, on Windows, the DLL.');
    stream = RandStream('twister', 'Seed', 1);
    bits = randi(stream, [0 255], 60, 32, 'uint8'); numbers = rand(stream, 60, 128, 'single');
    input = defaultInput();
    input.matching.k = 10;
    input.matching.threshold = 10; % for binary features

    for count = [1 3 60]
        binary = binaryFeatures(bits(1:count, :));

        for list = {{binary, binary, binary}, {numbers(1:count, :), numbers(1:count, :), numbers(1:count, :)}}

            for bruteForce = [false true]
                input.matching.bruteForce = bruteForce;
                pairs = featureMatchingGlobal(input, struct('descriptors', list{1}));
                verifyNumElements(testCase, pairs, 3);
                verifyTrue(testCase, all(vertcat(pairs.matches) <= count, 'all'));
            end

        end

    end

end

function testScratchIsUnique(testCase)
    % With Unique = true, no feature is used twice
    d = testCase.TestData.descriptors;
    matches = matchFeaturesScratch(d{1}, [d{2}; d{2}(1:50, :) + 0.05], 'MaxRatio', 1, 'MatchThreshold', 100);
    verifyEqual(testCase, numel(unique(matches(:, 1))), size(matches, 1));
    verifyEqual(testCase, numel(unique(matches(:, 2))), size(matches, 1));
end

function tf = hasGlobalMatching
    % The MEX function of global matching is there, and on Windows also the DLL
    tf = exist('flann_knn_win', 'file') == 3 && (~ispc || isfile(loadOpenCV()));
end

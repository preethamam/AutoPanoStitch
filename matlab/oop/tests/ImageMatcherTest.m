classdef ImageMatcherTest < SyntheticTestCase
    %IMAGEMATCHERTEST Tests of the verified links and the panoramas they form.

    properties (TestParameter)
        % UseMATLAB, UseGPU, Method, NearestNeighbor, Pairwise
        matcher = struct('gpu', {{true, true, 'Exhaustive', 'kdtree', true}}, ...
            'libraryExact', {{true, false, 'Exhaustive', 'kdtree', true}}, ...
            'libraryApproximate', {{true, false, 'Approximate', 'kdtree', true}}, ...
            'ownExact', {{false, false, 'Exhaustive', 'kdtree', true}}, ...
            'ownPca', {{false, false, 'Approximate', 'pca2nn', true}}, ...
            'ownTree', {{false, false, 'Approximate', 'kdtree', true}}, ...
            'ownSubset', {{false, false, 'Approximate', 'subsetpdist2', true}}, ...
            'global', {{true, false, 'Exhaustive', 'kdtree', false}})
        verification = struct('library', {{true, 'ransac'}}, 'ransac', {{false, 'ransac'}}, 'mlesac', {{false, 'mlesac'}})
    end

    methods (TestClassSetup)
        function startWorkers(testCase)
            % A small pool starts much faster than one with all workers
            testCase.openPool();
        end
    end

    methods (Test)
        function testFewFeatures(testCase, matcher)
            % Images with 0, 1 or 2 features stop neither the matching nor the linking
            testCase.assumeTrue(matcher{5} || ispc);
            stream = RandStream('twister', 'Seed', 1);
            descriptors = rand(stream, 300, 128, 'single'); points = 700 * rand(stream, 300, 2);
            counts = [300 300 2 1 0 1 300 300 300]; % more images than candidates per image
            images = testCase.imagesFrom(arrayfun(@(n) points(1:n, :), counts, 'UniformOutput', false), ...
                arrayfun(@(n) descriptors(1:n, :), counts, 'UniformOutput', false), [800 800]);
            settings = testCase.quietSettings();
            [settings.Matching.UseMATLAB, settings.Matching.UseGPU, settings.Matching.Method, ...
                settings.Matching.NearestNeighbor, settings.Matching.Pairwise] = matcher{:};
            pairs = autopanostitch.matching.FeatureMatcher.create(settings).match(images);
            [links, components] = autopanostitch.verification.ImageMatcher(settings.Verification).match(images, pairs);
            testCase.verifyTrue(all(ismember([links.I, links.J], find(counts == 300))));
            testCase.verifyNumElements(components, numel(counts));
        end

        function testTwoPanoramas(testCase, verification)
            % Two scenes give two components, with the true homographies
            rng(7);
            [~, sizes, keypoints, links] = testCase.rotatingScene(0:12:36, 900, [600 800], 0.3);
            shifted = links;
            for k = 1:numel(links), shifted(k).I = links(k).I + 4; shifted(k).J = links(k).J + 4; end
            images = testCase.imagesFrom([keypoints, keypoints], cell(1, 8), sizes(1, 1:2));
            settings = autopanostitch.settings.Verification();
            [settings.UseMATLAB, settings.Method] = verification{:};
            [found, components] = autopanostitch.verification.ImageMatcher(settings).match(images, [links, shifted]);
            testCase.verifyEqual(reshape(components, 1, []), [1 1 1 1 2 2 2 2]);
            testCase.verifyNumElements(found, 2 * numel(links));
            center = found(1).H * [400; 300; 1]; truth = links(1).H * [400; 300; 1];
            testCase.verifyEqual(center(1:2) / center(3), truth(1:2) / truth(3), 'AbsTol', 1);
        end

        function testRepeatable(testCase)
            % The links depend on the seed only, not on the global random numbers
            rng(7);
            [~, sizes, keypoints, links] = testCase.rotatingScene(0:12:36, 900, [600 800], 0.5);
            images = testCase.imagesFrom(keypoints, cell(1, 4), sizes(1, 1:2));
            verifier = autopanostitch.verification.ImageMatcher(autopanostitch.settings.Verification());
            first = verifier.match(images, links);
            rng(8);
            testCase.verifyEqual(verifier.match(images, links), first);
        end
    end
end

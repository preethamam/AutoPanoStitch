classdef ImageMatcher
    %IMAGEMATCHER Verifies image pairs and finds the images that belong together.
    %
    % Syntax
    %   matcher = autopanostitch.verification.ImageMatcher(settings, log)
    %   [links, components] = matcher.match(images, pairs)
    %
    % Inputs
    %   settings - Settings group Verification.
    %   log      - MessageLog object (default: a silent one).
    %
    % See also: autopanostitch.matching.FeatureMatcher, autopanostitch.verification.HomographyEstimator

    properties (SetAccess = immutable)
        Settings (1, 1) autopanostitch.settings.Verification
        Estimator
        Log
    end

    methods
        function obj = ImageMatcher(settings, log)
            arguments
                settings (1, 1) autopanostitch.settings.Verification = autopanostitch.settings.Verification()
                log (1, 1) autopanostitch.utils.MessageLog = autopanostitch.utils.MessageLog()
            end

            obj.Settings = settings;
            obj.Estimator = autopanostitch.verification.HomographyEstimator.create(settings);
            obj.Log = log;
        end

        function [links, components, putative] = match(obj, images, pairs)
            %MATCH Find the image pairs that show the same scene.
            %
            % Syntax
            %   [links, components, putative] = obj.match(images, pairs)
            %
            % Description
            %   Keeps the best candidates of each image, fits a homography to the matches
            %   of each candidate pair and accepts the pair if enough matches agree.
            %
            % Inputs
            %   images - 1-by-N Image array. Uses Size and Keypoints, and Pixels to find
            %            captions printed on the images.
            %   pairs  - ImagePair array from a FeatureMatcher.
            %
            % Outputs
            %   links      - ImagePair array of the accepted pairs with inlier matches and
            %                homographies.
            %   components - 1-by-N panorama number of each image.
            %   putative   - ImagePair array of the candidate pairs.

            arguments
                obj (1, 1)
                images (1, :) autopanostitch.images.Image
                pairs (1, :) autopanostitch.matching.ImagePair
            end

            N = numel(images);

            % Captions and logos printed on the images must not align them
            pairs = obj.dropStaticMatches(pairs, images);
            putative = obj.selectCandidates(pairs, N, obj.Settings.MaxCandidates);
            obj.Log.add('Image matching | Top-m filtering: %d pairs instead of %d pairwise image matches (%.1f%% reduction)\n', ...
                numel(putative), numel(pairs), 100 * (1 - numel(putative) / max(numel(pairs), 1)));

            % An image with very few features has candidates without any match
            putative = putative(putative.matchCounts() >= 4); % a homography needs 4

            % Only the matched points go to the workers
            P1 = arrayfun(@(p) images(p.I).Keypoints(p.Matches(:, 1), :), putative, 'UniformOutput', false);
            P2 = arrayfun(@(p) images(p.J).Keypoints(p.Matches(:, 2), :), putative, 'UniformOutput', false);
            longSide = arrayfun(@(p) max([images([p.I, p.J]).Size]), putative);
            [found, isWeak] = deal(cell(1, numel(putative)));

            parfor p = 1:numel(putative)
                [found{p}, isWeak{p}] = obj.verifyPair(putative(p), P1{p}, P2{p}, longSide(p)); %#ok<PFBNS>
            end

            accepted = find(~cellfun(@isempty, found));
            links = [autopanostitch.matching.ImagePair.empty(1, 0), found{accepted}];
            links = obj.closeLoops(links, [false(1, 0), isWeak{accepted}], N);

            % Images that are linked, directly or through others, form one panorama
            components = conncomp(obj.linkGraph(links, N));
        end

        function [link, isWeak] = verifyPair(obj, pair, P1, P2, longSide)
            %VERIFYPAIR Fit a homography to one pair and decide whether it is a match.
            %
            % Syntax
            %   [link, isWeak] = obj.verifyPair(pair, P1, P2, longSide)
            %
            % Inputs
            %   pair     - Struct with the fields i, j, matches.
            %   P1, P2   - K-by-2 matched points [x y] in image i and j.
            %   longSide - Largest side of the two images in pixels.
            %
            % Outputs
            %   link   - Struct with the fields i, j, matches, H; [] if rejected.
            %   isWeak - true if the pair fails the match test, but may close a loop.

            arguments
                obj (1, 1)
                pair (1, 1) autopanostitch.matching.ImagePair
                P1 (:, 2) double
                P2 (:, 2) double
                longSide (1, 1) double {mustBePositive}
            end

            link = [];
            stream = autopanostitch.utils.RandomStreams.forPair(obj.Settings.Seed, pair.I, pair.J);
            fitHomography = @(P1, P2) obj.Estimator.estimate(P2, P1, stream); % image j to image i
            isWeak = false;
            matches = pair.Matches;
            nf = size(matches, 1);

            [H, inliers] = fitHomography( P1, P2);
            ni = nnz(inliers);

            if ni <= 8 + 0.3 * nf
                % Count each match once, in case the matcher lists repeats
                nfU = size(unique(matches, 'rows'), 1);
                niU = size(unique(matches(inliers, :), 'rows'), 1);
                isWeak = niU >= 30 && niU > 8 + 0.1 * nfU;
                if ~isWeak, return, end
            end

            matches = matches(inliers, :); P1 = P1(inliers, :); P2 = P2(inliers, :);

            % Drop wrong matches that the homography bent itself to fit
            isExtreme = obj.findExtremeOutliers(P1, P2, longSide);

            if any(isExtreme) && nnz(~isExtreme) >= 4
                matches = matches(~isExtreme, :);
                [refined, inliers] = fitHomography( P1(~isExtreme, :), P2(~isExtreme, :));

                if ~isempty(refined)
                    matches = matches(inliers, :);
                    H = refined;
                end

                if isempty(matches), return, end
            end

            link = pair;
            link.Matches = matches;
            link.H = H;
        end
    end

    methods (Static)
        function matchGraph = linkGraph(links, N)
            %LINKGRAPH Graph of the linked images, weighted with the number of matches.
            %
            % Syntax
            %   matchGraph = ImageMatcher.linkGraph(links, N)
            %
            % Inputs
            %   links - ImagePair array of the accepted pairs.
            %   N     - Number of images.
            %
            % Outputs
            %   matchGraph - Graph with N nodes.

            arguments
                links (1, :) autopanostitch.matching.ImagePair
                N (1, 1) double {mustBeInteger, mustBeNonnegative}
            end

            matchGraph = graph([links.I], [links.J], links.matchCounts(), N);
        end
    end

    methods (Access = private)
        function links = closeLoops(obj, links, isWeak, N)
            %CLOSELOOPS Drop weak links, except those that close a loop.
            %
            % Syntax
            %   links = obj.closeLoops(links, isWeak, N)
            %
            % Description
            %   A 360 deg panorama can lose the one pair that closes it when that pair sees
            %   close objects (parallax: a single homography fits only part of the matches).
            %   The focal length then drifts and both ends show the same scene. A weak pair
            %   is kept only if its images are already in the same panorama and at least
            %   minHops links apart, so weak pairs never join separate panoramas or add
            %   redundant links between neighbors.
            %
            % Inputs
            %   links  - Struct array of accepted and weak pairs.
            %   isWeak - 1-by-L logical, true for weak pairs.
            %   N      - Number of images.
            %
            % Outputs
            %   links - Links to use.

            arguments
                obj (1, 1)
                links (1, :) autopanostitch.matching.ImagePair
                isWeak (1, :) logical
                N (1, 1) double {mustBeInteger, mustBePositive}
            end

            if ~any(isWeak), return, end

            minHops = 4;
            i = [links.I]; j = [links.J];
            hops = distances(graph(i(~isWeak), j(~isWeak), [], N));
            hops = hops(sub2ind([N, N], i, j));
            keepWeak = isWeak & isfinite(hops) & hops >= minHops;

            for l = links(keepWeak)
                obj.Log.add('Image matching | Loop closure: kept weak pair %d-%d (%d inliers)\n', l.I, l.J, size(l.Matches, 1));
            end

            links = links(~isWeak | keepWeak);
        end

        function pairs = dropStaticMatches(obj, pairs, images)
            %DROPSTATICMATCHES Remove matches of captions and logos printed on the images.
            %
            % Syntax
            %   pairs = obj.dropStaticMatches(pairs, images)
            %
            % Description
            %   A caption, scale bar, logo or time stamp is at the same pixels in every
            %   image. Its matches do not move, agree perfectly, and can outnumber the
            %   matches of the scene. RANSAC then returns the identity and all images are
            %   stacked on top of each other. Matches that move less than 1 pixel are
            %   removed if the two images do not look alike when laid on top of each other.
            %   Images that do look alike (duplicates, camera at rest) keep all matches.
            %
            % Inputs
            %   pairs  - Struct array with the fields i, j, matches.
            %   images - 1-by-N struct array with the fields image, size, keypoints.
            %
            % Outputs
            %   pairs - Same struct array without the static matches.
            %
            % Notes
            %   - On 169 image sets the correlation was 0.997 or more for duplicates and
            %     nearly unmoved images, and below 0.5 for images that share a caption.

            arguments
                obj (1, 1)
                pairs (1, :) autopanostitch.matching.ImagePair
                images (1, :) autopanostitch.images.Image
            end

            maxShift = 1;         % pixels; a static match moves less than this
            minStatic = 8;        % fewer static matches cannot link two images
            minSimilarity = 0.9;  % correlation of two images that really coincide

            small = cell(1, numel(images)); % reduced gray images, made when needed
            nPairs = 0;
            nDropped = 0;

            for p = 1:numel(pairs)
                i = pairs(p).I; j = pairs(p).J; matches = pairs(p).Matches;
                if size(matches, 1) < minStatic || ~isequal(images(i).Size(1:2), images(j).Size(1:2)), continue, end

                shift = vecnorm(images(i).Keypoints(matches(:, 1), :) - images(j).Keypoints(matches(:, 2), :), 2, 2);
                isStatic = shift < maxShift;
                if nnz(isStatic) < minStatic, continue, end

                for k = [i, j]
                    if isempty(small{k})
                        small{k} = imresize(im2single(im2gray(images(k).Pixels)), 0.25, 'box');
                    end
                end

                if corr2(small{i}, small{j}) < minSimilarity
                    pairs(p).Matches = matches(~isStatic, :);
                    nPairs = nPairs + 1;
                    nDropped = nDropped + nnz(isStatic);
                end
            end

            if nPairs > 0
                obj.Log.add('Image matching | Ignored %d static matches (caption or logo) in %d image pairs\n', ...
                    nDropped, nPairs);
            end
        end
    end

    methods (Static, Access = private)
        function isExtreme = findExtremeOutliers(P1, P2, imageDim)
            %FINDEXTREMEOUTLIERS Find wrong matches among the inliers of a homography.
            %
            % Syntax
            %   isExtreme = obj.findExtremeOutliers(P1, P2, imageDim)
            %
            % Description
            %   When two images overlap in a narrow strip, the matches hardly constrain
            %   the 8 parameters of a homography. It can squash the image to pass through
            %   a wrong match far away, which then counts as an inlier. The rotation model
            %   of the bundle adjustment cannot do that, and the wrong match spoils it.
            %   A similarity (shift, rotation, scale) cannot bend either. It is fitted to
            %   the majority of the matches, and matches far away from it are wrong.
            %
            % Inputs
            %   P1       - K-by-2 matched points [x y] in image i.
            %   P2       - K-by-2 matched points [x y] in image j.
            %   imageDim - Largest side of the two images in pixels.
            %
            % Outputs
            %   isExtreme - K-by-1 logical, true for wrong matches.
            %
            % Notes
            %   - On 169 image sets correct matches were at most 0.24 of the image size
            %     away from the similarity, also with parallax and wide angles. Wrong
            %     matches were at least 0.55 away.

            arguments
                P1 (:, 2) double
                P2 (:, 2) double
                imageDim (1, 1) double {mustBePositive}
            end

            maxOffset = 0.4;  % of the image size
            numTrials = 500;  % similarities tried, each from two matches

            % As complex numbers, a similarity is z1 = s*z2 + t
            z1 = complex(P1(:, 1), P1(:, 2));
            z2 = complex(P2(:, 1), P2(:, 2));
            K = numel(z1);
            isExtreme = false(K, 1);

            % Own random stream: repeatable, and the global stream is not changed
            stream = RandStream('twister', 'Seed', 0);
            a = randi(stream, K, 1, numTrials);
            b = randi(stream, K, 1, numTrials);
            valid = abs(z2(a) - z2(b)) > 1;
            a = a(valid);
            b = b(valid);

            if isempty(a)
                return;
            end

            % Similarity with the smallest median error
            s = (z1(a) - z1(b)) ./ (z2(a) - z2(b));
            t = z1(a) - s .* z2(a);
            err = abs(z1 - (z2 * s.' + t.'));
            [medErr, best] = min(median(err, 1));
            err = err(:, best);

            % Least-squares fit to the matches near it
            near = err <= max(3 * medErr, 3);

            if nnz(near) >= 3
                x = [z2(near), ones(nnz(near), 1)] \ z1(near);
                err = abs(z1 - (z2 * x(1) + x(2)));
            end

            isExtreme = err > maxOffset * imageDim;
        end

        function pairs = selectCandidates(pairs, N, maxCandidates)
            %SELECTCANDIDATES Keep the pairs that share the most putative matches.
            %
            % Syntax
            %   pairs = obj.selectCandidates(pairs, N, maxCandidates)
            %
            % Inputs
            %   pairs         - Struct array of putative matches of all image pairs.
            %   N             - Number of images.
            %   maxCandidates - Pairs to keep per image (Brown-Lowe: 6).
            %
            % Outputs
            %   pairs - Pairs that are among the best ones of at least one of their images.

            arguments
                pairs (1, :) autopanostitch.matching.ImagePair
                N (1, 1) double {mustBeInteger, mustBePositive}
                maxCandidates (1, 1) double {mustBeInteger, mustBePositive}
            end

            if isempty(pairs), return, end

            i = [pairs.I]; j = [pairs.J];
            counts = accumarray([i, j; j, i]', repmat(pairs.matchCounts(), 1, 2), [N, N]);
            [~, order] = sort(counts, 2, 'descend');
            best = order(:, 1:min(maxCandidates, N - 1));

            isCandidate = false(N);
            isCandidate(sub2ind([N, N], repmat((1:N)', 1, size(best, 2)), best)) = true;
            isCandidate = isCandidate | isCandidate';
            pairs = pairs(isCandidate(sub2ind([N, N], i, j)));
        end
    end
end

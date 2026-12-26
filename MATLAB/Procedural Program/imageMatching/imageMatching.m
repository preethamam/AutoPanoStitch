function [links, components] = imageMatching(input, images, pairs)
    %IMAGEMATCHING Verify image pairs and find panorama components.
    %
    % Syntax
    %   [links, components] = imageMatching(input, images, pairs)
    %
    % Description
    %   Verifies the putative feature matches between image pairs and groups the
    %   images into panoramas:
    %     0) Drops static matches: a caption, logo or time stamp printed on the
    %        images matches itself at the same position in every image.
    %     1) Selects candidate pairs: each image is paired with the maxCandidates
    %        images it shares the most putative matches with.
    %     2) Fits a robust geometric model (RANSAC or MLESAC) to each candidate
    %        pair in parallel and accepts the pair if it has enough inliers.
    %        Wrong matches that only a distorted model fits are then dropped.
    %     3) Restores weak pairs that close a loop (e.g., a 360 deg panorama).
    %     4) Finds the connected components of the match graph. Each component
    %        with two or more images is a panorama.
    %
    % Inputs
    %   input  - Settings struct (see inputs.m). Uses input.verification.
    %   images - 1-by-N struct array from loadImages. Uses image, size, keypoints.
    %   pairs  - Struct array of putative matches from featureMatchingPairwise or
    %            featureMatchingGlobal, with the fields i, j, matches.
    %
    % Outputs
    %   links      - 1-by-L struct array of the accepted pairs with the fields
    %                  i, j    - image indices, i < j
    %                  matches - K-by-2 inlier matches [index_i index_j]
    %                  H       - 3-by-3 transform, maps points in image j to image i.
    %   components - 1-by-N connected component label of each image.
    %
    % Notes
    %   - Pairs with fewer than 4 putative matches are skipped.
    %   - With ni inliers out of nf putative matches, a pair is accepted if
    %     ni > 8 + 0.3*nf (Brown-Lowe).
    %   - A pair that fails this test is weak if it has at least 30 inliers and
    %     more than 8 + 0.1*nf, counting each distinct match once. A weak pair is
    %     kept only if accepted pairs already connect its two images through at
    %     least 4 links, so it can close a loop but never join two panoramas.
    %   - Pairs are always matched with a projective transform. It fits every camera
    %     motion, which is found later, in the bundle adjustment.
    %
    % See also: estgeotform2d, estimateTransformationRANSAC, estimateTransformationMLESAC,
    %           recognizePanoramas, graph, conncomp

    arguments
        input (1, 1) struct
        images (1, :) struct
        pairs (1, :) struct
    end

    N = numel(images);
    options = input.verification;

    % Captions and logos printed on the images must not align them
    pairs = dropStaticMatches(pairs, images);

    putative = selectCandidates(pairs, N, options.maxCandidates);
    fprintf('Image matching | Top-m filtering: %d pairs instead of %d pairwise image matches (%.1f%% reduction)\n', ...
        numel(putative), numel(pairs), 100 * (1 - numel(putative) / max(numel(pairs), 1)));

    % An image with very few features has candidates without any match
    putative = putative(arrayfun(@(p) size(p.matches, 1), putative) >= 4); % a homography needs 4

    % Only the matched points go to the workers
    P1 = arrayfun(@(p) images(p.i).keypoints(p.matches(:, 1), :), putative, 'UniformOutput', false);
    P2 = arrayfun(@(p) images(p.j).keypoints(p.matches(:, 2), :), putative, 'UniformOutput', false);
    longSide = arrayfun(@(p) max([images([p.i, p.j]).size]), putative);
    [links, isWeak] = deal(cell(1, numel(putative)));

    parfor p = 1:numel(putative)
        [links{p}, isWeak{p}] = verifyPair(options, putative(p), P1{p}, P2{p}, longSide(p));
    end

    accepted = find(~cellfun(@isempty, links));
    links = [struct('i', {}, 'j', {}, 'matches', {}, 'H', {}), links{accepted}];
    links = closeLoops(links, [false(1, 0), isWeak{accepted}], N);
    if options.showMatches, showMatches(images, putative, links); end

    % Images that are linked, directly or through others, form one panorama
    matchGraph = graph([links.i], [links.j], arrayfun(@(l) size(l.matches, 1), links), N);
    components = conncomp(matchGraph);
    if options.showGraph, showMatchGraph(matchGraph); end
end

%--------------------------------------------------------------------------------------------------------
% Auxiliary functions
%--------------------------------------------------------------------------------------------------------
function pairs = selectCandidates(pairs, N, maxCandidates)
    %SELECTCANDIDATES Keep the pairs that share the most putative matches.
    %
    % Syntax
    %   pairs = selectCandidates(pairs, N, maxCandidates)
    %
    % Inputs
    %   pairs         - Struct array of putative matches of all image pairs.
    %   N             - Number of images.
    %   maxCandidates - Pairs to keep per image (Brown-Lowe: 6).
    %
    % Outputs
    %   pairs - Pairs that are among the best ones of at least one of their images.

    arguments
        pairs (1, :) struct
        N (1, 1) double {mustBeInteger, mustBePositive}
        maxCandidates (1, 1) double {mustBeInteger, mustBePositive}
    end

    if isempty(pairs), return, end

    i = [pairs.i]; j = [pairs.j];
    counts = accumarray([i, j; j, i]', repmat(arrayfun(@(p) size(p.matches, 1), pairs), 1, 2), [N, N]);
    [~, order] = sort(counts, 2, 'descend');
    best = order(:, 1:min(maxCandidates, N - 1));

    isCandidate = false(N);
    isCandidate(sub2ind([N, N], repmat((1:N)', 1, size(best, 2)), best)) = true;
    isCandidate = isCandidate | isCandidate';
    pairs = pairs(isCandidate(sub2ind([N, N], i, j)));
end

function [link, isWeak] = verifyPair(options, pair, P1, P2, longSide)
    %VERIFYPAIR Fit a homography to one pair and decide whether it is a match.
    %
    % Syntax
    %   [link, isWeak] = verifyPair(options, pair, P1, P2, longSide)
    %
    % Inputs
    %   options  - Struct input.verification.
    %   pair     - Struct with the fields i, j, matches.
    %   P1, P2   - K-by-2 matched points [x y] in image i and j.
    %   longSide - Largest side of the two images in pixels.
    %
    % Outputs
    %   link   - Struct with the fields i, j, matches, H; [] if rejected.
    %   isWeak - true if the pair fails the match test, but may close a loop.

    arguments
        options (1, 1) struct
        pair (1, 1) struct
        P1 (:, 2) double
        P2 (:, 2) double
        longSide (1, 1) double {mustBePositive}
    end

    link = [];
    isWeak = false;
    matches = pair.matches;
    nf = size(matches, 1);

    [inliers, H] = fitHomography(options, P1, P2);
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
    isExtreme = findExtremeOutliers(P1, P2, longSide);

    if any(isExtreme) && nnz(~isExtreme) >= 4
        matches = matches(~isExtreme, :);
        [inliers, refined] = fitHomography(options, P1(~isExtreme, :), P2(~isExtreme, :));

        if ~isempty(refined)
            matches = matches(inliers, :);
            H = refined;
        end

        if isempty(matches), return, end
    end

    link = struct('i', pair.i, 'j', pair.j, 'matches', matches, 'H', H);
end

function links = closeLoops(links, isWeak, N)
    %CLOSELOOPS Drop weak links, except those that close a loop.
    %
    % Syntax
    %   links = closeLoops(links, isWeak, N)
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
        links (1, :) struct
        isWeak (1, :) logical
        N (1, 1) double {mustBeInteger, mustBePositive}
    end

    if ~any(isWeak), return, end

    minHops = 4;
    i = [links.i]; j = [links.j];
    hops = distances(graph(i(~isWeak), j(~isWeak), [], N));
    hops = hops(sub2ind([N, N], i, j));
    keepWeak = isWeak & isfinite(hops) & hops >= minHops;

    for l = links(keepWeak)
        fprintf('Image matching | Loop closure: kept weak pair %d-%d (%d inliers)\n', l.i, l.j, size(l.matches, 1));
    end

    links = links(~isWeak | keepWeak);
end

function pairs = dropStaticMatches(pairs, images)
    %DROPSTATICMATCHES Remove matches of captions and logos printed on the images.
    %
    % Syntax
    %   pairs = dropStaticMatches(pairs, images)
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
        pairs (1, :) struct
        images (1, :) struct
    end

    maxShift = 1;         % pixels; a static match moves less than this
    minStatic = 8;        % fewer static matches cannot link two images
    minSimilarity = 0.9;  % correlation of two images that really coincide

    small = cell(1, numel(images)); % reduced gray images, made when needed
    nPairs = 0;
    nDropped = 0;

    for p = 1:numel(pairs)
        i = pairs(p).i; j = pairs(p).j; matches = pairs(p).matches;
        if size(matches, 1) < minStatic || ~isequal(images(i).size(1:2), images(j).size(1:2)), continue, end

        shift = vecnorm(images(i).keypoints(matches(:, 1), :) - images(j).keypoints(matches(:, 2), :), 2, 2);
        isStatic = shift < maxShift;
        if nnz(isStatic) < minStatic, continue, end

        for k = [i, j]
            if isempty(small{k})
                small{k} = imresize(im2single(im2gray(images(k).image)), 0.25, 'box');
            end
        end

        if corr2(small{i}, small{j}) < minSimilarity
            pairs(p).matches = matches(~isStatic, :);
            nPairs = nPairs + 1;
            nDropped = nDropped + nnz(isStatic);
        end
    end

    if nPairs > 0
        fprintf('Image matching | Ignored %d static matches (caption or logo) in %d image pairs\n', ...
            nDropped, nPairs);
    end
end

function isExtreme = findExtremeOutliers(P1, P2, imageDim)
    %FINDEXTREMEOUTLIERS Find wrong matches among the inliers of a homography.
    %
    % Syntax
    %   isExtreme = findExtremeOutliers(P1, P2, imageDim)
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

function [inliers, H] = fitHomography(options, P1, P2)
    %FITHOMOGRAPHY Robustly fit a projective transform to matched points.
    %
    % Syntax
    %   [inliers, H] = fitHomography(options, P1, P2)
    %
    % Inputs
    %   options - Struct input.verification. Uses useMATLAB, method, maxTrials,
    %             maxDistance and confidence.
    %   P1, P2  - K-by-2 matched points [x y] in image i and j.
    %
    % Outputs
    %   inliers - K-by-1 logical, true for matches that fit the transform.
    %   H       - 3-by-3 transform, maps P2 to P1; [] if the custom estimators
    %             find none.

    arguments
        options (1, 1) struct
        P1 (:, 2) double
        P2 (:, 2) double
    end

    if options.useMATLAB
        [model, inliers, ~] = estgeotform2d(P2, P1, 'projective', 'Confidence', options.confidence, ...
            'MaxNumTrials', options.maxTrials, 'MaxDistance', options.maxDistance);
        H = model.A;
        return
    end

    switch options.method
        case 'ransac', [H, inliers] = estimateTransformationRANSAC(P2, P1, 'projective', options);
        case 'mlesac', [H, inliers] = estimateTransformationMLESAC(P2, P1, 'projective', options);
        otherwise, error('imageMatching:Method', 'input.verification.method must be ''ransac'' or ''mlesac''.');
    end
end

function showMatches(images, putative, links)
    %SHOWMATCHES Plot the putative and the inlier matches of every link.
    %
    % Syntax
    %   showMatches(images, putative, links)
    %
    % Inputs
    %   images   - 1-by-N struct array with the fields image, keypoints.
    %   putative - Struct array of putative matches (fields i, j, matches).
    %   links    - Struct array of accepted pairs (fields i, j, matches).
    %
    % Notes
    %   The links are shown one after another in the same figure.

    arguments
        images (1, :) struct
        putative (1, :) struct
        links (1, :) struct
    end

    figure('Name', 'Matches');

    for link = links
        first = images(link.i); second = images(link.j);
        pair = putative([putative.i] == link.i & [putative.j] == link.j);
        titles = {sprintf('Images %d and %d: putative matches', link.i, link.j), 'Inlier matches'};
        lists = {pair.matches, link.matches};

        for k = 1:2
            subplot(2, 1, k);
            showMatchedFeatures(first.image, second.image, first.keypoints(lists{k}(:, 1), :), ...
                second.keypoints(lists{k}(:, 2), :), 'montage');
            title(titles{k});
        end

        pause(1);
    end
end

function showMatchGraph(matchGraph)
    %SHOWMATCHGRAPH Display the match counts and the graph of the linked images.
    %
    % Syntax
    %   showMatchGraph(matchGraph)
    %
    % Inputs
    %   matchGraph - Undirected graph; the edge weights are inlier counts.

    arguments
        matchGraph (1, 1) graph
    end

    figure('Name', 'Adjacency matrix');
    imagesc(full(adjacency(matchGraph, 'weighted')));
    axis equal tight;
    colormap jet;
    colorbar;
    title('Match counts');
    xlabel('Image j');
    ylabel('Image i');

    figure('Name', 'Graph view');
    plot(matchGraph);
    axis equal tight;
end

function pairs = featureMatchingGlobal(input, images)
    %FEATUREMATCHINGGLOBAL Match the features of all images together (AutoStitch).
    %
    % Syntax
    %   pairs = featureMatchingGlobal(input, images)
    %
    % Description
    %   Global nearest neighbor search with a ratio test, similar to Brown and Lowe
    %   (IJCV 2007):
    %     1. The descriptors of all images are pooled.
    %     2. Every descriptor finds its k nearest neighbors in the pool.
    %     3. Neighbors in its own image are removed.
    %     4. A neighbor passes Lowe's ratio test against the next neighbor. The
    %        first one that passes is kept for each image.
    %   There is no pairwise search, whose cost grows with the square of the number
    %   of images. Needs the MEX files in the folder mex.
    %
    % Inputs
    %   input  - Settings struct (see inputs.m). Uses input.matching:
    %              k          - neighbors per descriptor; one of them is the
    %                           descriptor itself and the ratio test needs two
    %                           others, so use 3 or more
    %              maxRatio   - ratio threshold
    %              bruteForce - true: brute-force search for binary descriptors.
    %   images - 1-by-N struct array from loadImages. Uses descriptors: K-by-D matrix
    %            (SIFT, SURF, KAZE) or binaryFeatures object (ORB, BRISK).
    %
    % Outputs
    %   pairs - 1-by-N*(N-1)/2 struct array with the fields
    %             i, j    - image indices, i < j
    %             matches - K-by-2 uint32 feature indices [index_i index_j]. A match
    %                       that is found from both images is listed twice.
    %
    % See also: featureMatchingPairwise

    arguments
        input (1, 1) struct
        images (1, :) struct
    end

    N = numel(images);
    [i, j] = find(triu(true(N), 1));
    matches = cell(1, numel(i));

    [pool, isBinary, counts] = poolDescriptors({images.descriptors});

    if N > 1 && ~isempty(pool)
        neighbors = searchNeighbors(pool, isBinary, input.matching);
        clear pool
        matches = filterNeighbors(neighbors, counts, input.matching.maxRatio, [i, j]);
    end

    pairs = struct('i', num2cell(i(:)'), 'j', num2cell(j(:)'), 'matches', matches);
end

%--------------------------------------------------------------------------------------------------------
% Auxiliary functions
%--------------------------------------------------------------------------------------------------------
function [pool, isBinary, counts] = poolDescriptors(descriptors)
    %POOLDESCRIPTORS Put the descriptors of all images into one matrix.
    %
    % Syntax
    %   [pool, isBinary, counts] = poolDescriptors(descriptors)
    %
    % Inputs
    %   descriptors - 1-by-N cell array of matrices or binaryFeatures objects.
    %
    % Outputs
    %   pool     - F-by-D matrix: uint8 for binary descriptors, otherwise single
    %              with rows of unit length.
    %   isBinary - true for binary descriptors.
    %   counts   - N-by-1 number of descriptors of each image.

    arguments
        descriptors (1, :) cell
    end

    isBinary = any(cellfun(@(d) isa(d, 'binaryFeatures'), descriptors));

    if isBinary
        for k = 1:numel(descriptors)
            if isa(descriptors{k}, 'binaryFeatures')
                descriptors{k} = descriptors{k}.Features;
            else
                descriptors{k} = uint8([]);
            end
        end
    end

    counts = cellfun(@(d) size(d, 1), descriptors)';
    pool = vertcat(descriptors{counts > 0});

    if ~isBinary
        pool = single(pool);
        pool = pool ./ sqrt(sum(pool .^ 2, 2) + eps('single'));
    end

end

function neighbors = searchNeighbors(pool, isBinary, options)
    %SEARCHNEIGHBORS Nearest neighbors of every descriptor in the pool.
    %
    % Syntax
    %   neighbors = searchNeighbors(pool, isBinary, options)
    %
    % Inputs
    %   pool     - F-by-D descriptors.
    %   isBinary - true for binary descriptors.
    %   options  - Struct input.matching; uses k and bruteForce.
    %
    % Outputs
    %   neighbors - Struct with the F-by-k fields index and distance, nearest first.
    %               The index 0 marks a missing neighbor: hashing can find fewer
    %               than k.

    arguments
        pool (:, :) {mustBeNumeric}
        isBinary (1, 1) logical
        options (1, 1) struct
    end

    if ~isBinary
        search = {'flann', 4, 32}; % KD-trees and checks
    elseif options.bruteForce
        search = {'bf'};
    else
        search = {'flann'};
    end

    loadOpenCV();

    if exist('flann_knn_win', 'file') ~= 3
        error('featureMatchingGlobal:Mex', ['Global matching needs flann_knn_win, which is not compiled for this ', ...
            'system. Compile it as described in docs/matlab.md, or use input.matching.pairwise = true.']);
    end

    k = min(options.k, size(pool, 1)); % FLANN stops with an error for more
    [index, distance] = flann_knn_win(pool, pool, k, search{:});
    neighbors = struct('index', index, 'distance', distance);
end

function matches = filterNeighbors(neighbors, counts, maxRatio, pairs)
    %FILTERNEIGHBORS Ratio test for all descriptors at once.
    %
    % Syntax
    %   matches = filterNeighbors(neighbors, counts, maxRatio, pairs)
    %
    % Inputs
    %   neighbors - Struct from searchNeighbors.
    %   counts    - N-by-1 number of descriptors of each image.
    %   maxRatio  - Ratio threshold.
    %   pairs     - P-by-2 image pairs [i j] with i < j.
    %
    % Outputs
    %   matches - 1-by-P cell array of K-by-2 uint32 indices, [] without a match.

    arguments
        neighbors (1, 1) struct
        counts (:, 1) double
        maxRatio (1, 1) double
        pairs (:, 2) double
    end

    N = numel(counts); F = sum(counts);
    image = repelem((1:N)', counts);                                  % image of each descriptor
    local = uint32((1:F)' - repelem(cumsum(counts) - counts, counts)); % its index in that image

    % One row per neighbor, sorted by descriptor and distance
    k = size(neighbors.index, 2);
    query = repelem((1:F)', k);
    found = double(reshape(neighbors.index', [], 1));
    distance = reshape(neighbors.distance', [], 1);

    keep = found > 0; % hashing can find fewer than k neighbors
    query = query(keep); found = found(keep); distance = distance(keep);
    keep = image(found) ~= image(query);
    query = query(keep); found = found(keep); distance = distance(keep);

    % Compare each neighbor with the next one of the same descriptor
    pass = query(1:end - 1) == query(2:end) & ...
        distance(1:end - 1) ./ max(distance(2:end), eps('single')) <= maxRatio;
    query = query(pass); found = found(pass);

    % First match of a descriptor in each image
    [~, first] = unique([query, image(found)], 'rows', 'stable');
    query = query(first); found = found(first);

    % Sort the matches by image pair, in the order of the descriptors
    swap = image(query) > image(found);
    [query(swap), found(swap)] = deal(found(swap), query(swap));
    [~, pair] = ismember([image(query), image(found)], pairs, 'rows');
    [pair, order] = sort(pair);
    list = [local(query(order)), local(found(order))];

    matches = cell(1, size(pairs, 1));
    ends = cumsum(accumarray(pair, 1, [size(pairs, 1), 1]));
    starts = [0; ends(1:end - 1)] + 1;

    for p = find(ends >= starts)'
        matches{p} = list(starts(p):ends(p), :);
    end

end

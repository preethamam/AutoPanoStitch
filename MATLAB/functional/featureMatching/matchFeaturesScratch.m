function [matches, distance] = matchFeaturesScratch(features1, features2, options)
    %MATCHFEATURESSCRATCH Match two sets of descriptors without matchFeatures.
    %
    % Syntax
    %   [matches, distance] = matchFeaturesScratch(features1, features2)
    %   [matches, distance] = matchFeaturesScratch(..., Name = Value)
    %
    % Description
    %   Finds the two nearest neighbors of every descriptor and keeps the clear
    %   matches: the distance must be below MatchThreshold, and the nearest neighbor
    %   clearly closer than the second one (ratio test of Lowe).
    %
    % Inputs
    %   features1, features2 - Descriptors, one per row: numeric, bits (logical or
    %                          uint8 with the values 0 and 1) or binaryFeatures.
    %
    % Name-Value Arguments
    %   Method              - 'Exhaustive' (default) | 'Approximate'. Binary
    %                         descriptors are searched exactly in both cases.
    %   MatchThreshold      - Largest distance (default 3.5): percent of different bits
    %                         for binary descriptors (10 or more is common), otherwise
    %                         the sum of squared differences (SSD).
    %   MaxRatio            - Ratio test, (0, 1] (default 0.6).
    %   Unique              - true (default): use every feature once at most.
    %   ApproxFloatNNMethod - Approximate search of numeric descriptors: 'pca2nn'
    %                         (default) | 'kdtree' | 'subsetpdist2'.
    %   ApproxKDBucketSize  - Bucket size of 'kdtree' without its compiled function (default 40).
    %
    % Outputs
    %   matches  - K-by-2 indices [row of features1, row of features2].
    %   distance - K-by-1 distances, in the unit of MatchThreshold.
    %
    % See also: featureMatchingPairwise, matchFeatures

    arguments
        features1 {mustBeA(features1, {'numeric', 'logical', 'binaryFeatures'})}
        features2 {mustBeA(features2, {'numeric', 'logical', 'binaryFeatures'})}
        options.Method {mustBeTextScalar} = 'Exhaustive'
        options.MatchThreshold (1, 1) double {mustBeNonnegative} = 3.5
        options.MaxRatio (1, 1) double {mustBePositive, mustBeLessThanOrEqual(options.MaxRatio, 1)} = 0.6
        options.Unique (1, 1) logical = true
        options.ApproxFloatNNMethod {mustBeTextScalar} = 'pca2nn'
        options.ApproxKDBucketSize (1, 1) double {mustBeGreaterThanOrEqual(options.ApproxKDBucketSize, 1)} = 40
    end

    % Images with little detail can have no features
    matches = zeros(0, 2, 'uint32'); distance = zeros(0, 1, 'single');
    isNone = @(features) ~isa(features, 'binaryFeatures') && isempty(features);
    if isNone(features1) || isNone(features2), return, end

    [isBinary, A, B, nBits] = normalizeInputs(features1, features2);
    if isempty(A) || isempty(B), return, end

    isExact = strcmpi(validatestring(options.Method, {'Exhaustive', 'Approximate'}), 'Exhaustive');

    if isBinary
        [partner, nearest, second] = searchBinary(A, B, nBits, isExact);
        passed = nearest <= options.MaxRatio * second;
    else

        if max(abs(A(:))) > 2 || max(abs(B(:))) > 2 % unit vectors make the SSD comparable
            A = normalizeRowsL2(single(A)); B = normalizeRowsL2(single(B));
        end

        [partner, nearest, second] = searchNumeric(A, B, isExact, options);
        passed = nearest <= options.MaxRatio ^ 2 * second; % squared distances
    end

    keep = find(passed & nearest <= options.MatchThreshold & isfinite(nearest) & isfinite(second));
    matches = [keep, partner(keep)];
    distance = nearest(keep);
    if options.Unique, [matches, distance] = keepUnique(matches, distance); end
end

%--------------------------------------------------------------------------------------------------------
% Auxiliary functions
%--------------------------------------------------------------------------------------------------------
function [partner, nearest, second] = searchBinary(A, B, nBits, isExact)
    %SEARCHBINARY Two nearest neighbors of packed binary descriptors.
    %
    % Syntax
    %   [partner, nearest, second] = searchBinary(A, B, nBits, isExact)
    %
    % Inputs
    %   A, B    - Packed descriptors, uint8, one per row.
    %   nBits   - Bits per descriptor.
    %   isExact - true: one thread | false: several threads, also exact.
    %
    % Outputs
    %   partner         - Nearest row of B for each row of A.
    %   nearest, second - Distances in percent of different bits.

    arguments
        A (:, :) uint8
        B (:, :) uint8
        nBits (1, 1) double
        isExact (1, 1) logical
    end

    if isExact
        [partner, nearest, second] = nearest2HammingExhaustiveMEX(A, B);
    else
        [partner, nearest, second] = nearest2HammingExhaustiveOMPMEX(A, B);
    end

    second(~isfinite(second) | second == 0) = nBits; % no second neighbor
    nearest = (nearest / nBits) * 100;
    second = (second / nBits) * 100;
end

function [partner, nearest, second] = searchNumeric(A, B, isExact, options)
    %SEARCHNUMERIC Two nearest neighbors of numeric descriptors.
    %
    % Syntax
    %   [partner, nearest, second] = searchNumeric(A, B, isExact, options)
    %
    % Inputs
    %   A, B    - Descriptors, one per row.
    %   isExact - true: compare all descriptors.
    %   options - Options of matchFeaturesScratch.
    %
    % Outputs
    %   partner         - Nearest row of B for each row of A.
    %   nearest, second - Squared distances (SSD).

    arguments
        A (:, :) {mustBeNumeric}
        B (:, :) {mustBeNumeric}
        isExact (1, 1) logical
        options (1, 1) struct
    end

    if isExact
        [partner, nearest, second] = nearest2SSDExhaustive(A, B);
        return
    end

    switch lower(options.ApproxFloatNNMethod)
        case 'pca2nn'
            [partner, nearest, second] = nearest2ApproxFloatFast(A, B);
            return
        case 'kdtree'
            [partner, nearest, second] = nearest2KDTree(A, B, options.ApproxKDBucketSize);
            return
        case 'subsetpdist2'
            [partner, nearest, second] = nearest2SubsetPdist2(A, B, 12000);
        otherwise
            error('matchFeaturesScratch:Method', 'Unknown nearest neighbor search: %s', options.ApproxFloatNNMethod);
    end

    nearest = nearest .^ 2; second = second .^ 2;
end

function [matches, distance] = keepUnique(matches, distance)
    %KEEPUNIQUE Use every feature once at most, the closest matches first.
    %
    % Syntax
    %   [matches, distance] = keepUnique(matches, distance)
    %
    % Inputs
    %   matches  - K-by-2 indices.
    %   distance - K-by-1 distances.
    %
    % Outputs
    %   matches, distance - The remaining matches, sorted by distance.

    arguments
        matches (:, 2) {mustBeNumeric}
        distance (:, 1) {mustBeNumeric}
    end

    [distance, order] = sort(distance);
    matches = matches(order, :);

    % Rows of the first set are unique already, so only the partners can repeat
    [~, first] = unique(matches(:, 2), 'stable');
    matches = matches(first, :); distance = distance(first);
end

function Xn = normalizeRowsL2(X)
    %NORMALIZEROWSL2 L2-normalize each row of a matrix.
    %
    % Syntax
    %   Xn = normalizeRowsL2(X)
    %
    % Description
    %   Scales each row to unit L2 norm with a small epsilon for stability.
    %
    % Inputs
    %   X - N-by-D numeric matrix (single/double).
    %
    % Outputs
    %   Xn - N-by-D matrix with each row L2-normalized (same type as input).

    arguments
        X (:, :) {mustBeNumeric}
    end

    n = sqrt(sum(X .^ 2, 2)) + eps('single');
    Xn = X ./ n;
end

function [isBinary, A, B, nBits] = normalizeInputs(F1, F2)
    %NORMALIZEINPUTS Detect descriptor type and coerce to working form.
    %
    % Syntax
    %   [isBinary, A, B, nBits] = normalizeInputs(F1, F2)
    %
    % Description
    %   Accepts binaryFeatures, logical/uint8 0-1 matrices, or float matrices.
    %   Returns packed uint8 bytes for binary and single/double for float.
    %
    % Inputs
    %   F1, F2 - Descriptor sets (binaryFeatures, logical/uint8 0/1, or numeric vectors).
    %
    % Outputs
    %   isBinary - Logical flag true when inputs are binary descriptors.
    %   A, B     - Prepared descriptor matrices (packed uint8 for binary, numeric for float).
    %   nBits    - Number of bits per descriptor when binary (0 for float).

    arguments
        F1 {mustBeA(F1, {'numeric', 'logical', 'binaryFeatures'})}
        F2 {mustBeA(F2, {'numeric', 'logical', 'binaryFeatures'})}
    end

    if isa(F1, 'binaryFeatures') && isa(F2, 'binaryFeatures')
        % Packed bytes (each row packed bits). Keep as uint8 bytes.
        A = F1.Features; % N1-by-nbytes
        B = F2.Features; % N2-by-nbytes
        isBinary = true;
        nBits = size(A, 2) * 8;
    else
        % If both are logical/uint8 with 0/1, treat as binary UNPACKED bits
        f1isbin = (islogical(F1) || (isa(F1, 'uint8') && all((F1(:) == 0) | (F1(:) == 1))));
        f2isbin = (islogical(F2) || (isa(F2, 'uint8') && all((F2(:) == 0) | (F2(:) == 1))));

        if f1isbin && f2isbin
            % Pack into uint8 bytes for speed
            [A, nBits] = packBits(F1);
            [B, ~] = packBits(F2);
            isBinary = true;
        else
            % non-binary (float vectors)
            if ~isa(F1, 'single') && ~isa(F1, 'double'); F1 = single(F1); end
            if ~isa(F2, 'single') && ~isa(F2, 'double'); F2 = single(F2); end
            validateattributes(F1, {'single', 'double'}, {'2d', 'nonempty'});
            validateattributes(F2, {'single', 'double'}, {'2d', 'nonempty'});

            if size(F1, 2) ~= size(F2, 2)
                error('Descriptor dimensions must match for non-binary.');
            end

            A = F1; B = F2; isBinary = false; nBits = 0;
        end

    end

end

function [idx2, d1, d2] = nearest2SSDExhaustive(A, B)
    %NEAREST2SSDEXHAUSTIVE 2-NN under SSD for float descriptors.
    %
    % Syntax
    %   [idx2, d1, d2] = nearest2SSDExhaustive(A,B)
    %
    % Description
    %   Computes SSD in manageable blocks for memory efficiency.
    %
    % Inputs
    %   A - N1-by-D numeric descriptors.
    %   B - N2-by-D numeric descriptors.
    %
    % Outputs
    %   idx2   - N1-by-1 nearest row of B for each row of A.
    %   d1, d2 - N1-by-1 SSD distances for nearest and second-nearest.

    arguments
        A (:, :) {mustBeNumeric}
        B (:, :) {mustBeNumeric}
    end

    % Compute distances in chunks to control memory
    N1 = size(A, 1);
    N2 = size(B, 1);
    block = max(1, floor(1e7 / max(N2, 1))); % heuristic
    idx2 = zeros(N1, 1, 'uint32'); d1 = inf(N1, 1); d2 = inf(N1, 1);

    for i = 1:ceil(N1 / block)
        s = (i - 1) * block + 1;
        e = min(N1, i * block);
        Ablk = A(s:e, :);
        % Efficient SSD: ||a-b||^2 = ||a||^2 + ||b||^2 - 2a*b'
        a2 = sum(Ablk .^ 2, 2); % blk-by-1
        b2 = sum(B .^ 2, 2); % N2-by-1
        G = Ablk * B.'; % blk-by-N2
        D2 = a2 + b2.' - 2 * G; % SSD
        % find top-2 per row
        [best, idx] = min(D2, [], 2);
        D2(sub2ind(size(D2), (1:size(D2, 1))', idx)) = inf; % mask best
        second = min(D2, [], 2);

        idx2(s:e) = idx;
        d1(s:e) = best;
        d2(s:e) = second;
    end
end

function [idx2, d1, d2] = nearest2SubsetPdist2(A, B, subset)
    %NEAREST2SUBSETPDIST2 Approximate 2-NN via subset + pdist2.
    %
    % Syntax
    %   [idx2, d1, d2] = nearest2SubsetPdist2(A,B,subset)
    %
    % Description
    %   Returns Euclidean distances; caller may square to obtain SSD.
    %
    % Inputs
    %   A      - N1-by-D numeric descriptors.
    %   B      - N2-by-D numeric descriptors.
    %   subset - Scalar number of random candidate rows from B to consider.
    %
    % Outputs
    %   idx2   - N1-by-1 nearest row of B for each row of A.
    %   d1, d2 - N1-by-1 Euclidean distances to those neighbors.

    arguments
        A (:, :) {mustBeNumeric}
        B (:, :) {mustBeNumeric}
        subset (1, 1) double {mustBeInteger, mustBePositive}
    end

    subset = min(subset, size(B, 1));
    candB = randperm(size(B, 1), subset);
    B2 = B(candB, :);

    % single precision is faster
    if ~isa(A, 'single'), A = single(A); end
    if ~isa(B2, 'single'), B2 = single(B2); end

    % D: K x size(A,1), I: K x size(A,1), where K = min(2, size(B2,1))
    [D, I] = pdist2(B2, A, 'euclidean', 'Smallest', 2);

    % ----- EDGE CASE: only one candidate neighbor (size(B2,1) == 1) -----
    if size(D, 1) == 1
        % Duplicate the index row and make second distance slightly larger
        D = [D; D(1, :) + eps(D(1, :))];
        I = [I; I(1, :)];
    end

    idx2 = uint32(candB(I(1, :)).'); % map back into original B
    d1 = D(1, :).';
    d2 = D(2, :).';
end

function [partner, nearest, second] = nearest2KDTree(A, B, bucketSize)
    %NEAREST2KDTREE Fast approximate 2-NN with a k-d tree.
    %
    % Syntax
    %   [partner, nearest, second] = nearest2KDTree(A, B, bucketSize)
    %
    % Description
    %   Best-bin-first search as in Lowe, "Distinctive Image Features from
    %   Scale-Invariant Keypoints" (IJCV 2004): the most promising buckets first, and
    %   200 descriptors at most. It can miss a neighbor. Without the compiled
    %   function nearest2KDTreeMEX, knnsearch searches the tree exactly, which is
    %   very slow for long descriptors.
    %
    % Inputs
    %   A          - N1-by-D numeric descriptors.
    %   B          - N2-by-D numeric descriptors.
    %   bucketSize - Bucket size of knnsearch.
    %
    % Outputs
    %   partner         - N1-by-1 nearest row of B for each row of A (uint32).
    %   nearest, second - N1-by-1 squared distances (SSD).

    arguments
        A (:, :) {mustBeNumeric}
        B (:, :) {mustBeNumeric}
        bucketSize (1, 1) double {mustBeInteger, mustBePositive}
    end

    if exist('nearest2KDTreeMEX', 'file') == 3
        [partner, nearest, second] = nearest2KDTreeMEX(single(A), single(B));
        return
    end

    tree = createns(B, 'NSMethod', 'kdtree', 'Distance', 'euclidean', 'BucketSize', bucketSize);
    [neighbors, distances] = knnsearch(tree, A, 'K', 2);
    if size(distances, 2) == 1, distances(:, 2) = Inf; end % only one feature

    partner = uint32(neighbors(:, 1));
    nearest = distances(:, 1) .^ 2;
    second = distances(:, 2) .^ 2;
end

function [partner, nearest, second] = nearest2ApproxFloatFast(A, B)
    %NEAREST2APPROXFLOATFAST Fast approximate 2-NN for float descriptors.
    %
    % Syntax
    %   [partner, nearest, second] = nearest2ApproxFloatFast(A, B)
    %
    % Description
    %   Reduces the descriptors to 48 principal components, scales them to unit
    %   length and compares them in blocks of rows, on the GPU if there is one.
    %
    % Inputs
    %   A - N1-by-D numeric descriptors.
    %   B - N2-by-D numeric descriptors.
    %
    % Outputs
    %   partner         - N1-by-1 nearest row of B for each row of A.
    %   nearest, second - N1-by-1 SSD between unit vectors.

    arguments
        A (:, :) {mustBeNumeric}
        B (:, :) {mustBeNumeric}
    end

    numComponents = 48;
    blockRows = 4000;
    A = single(A); B = single(B);

    if size(A, 2) > numComponents % principal components of B for both sets
        center = mean(B, 1, 'omitnan');
        basis = pca(B - center, 'NumComponents', numComponents);
        A = (A - center) * basis;
        B = (B - center) * basis;
    end

    % Unit vectors: the SSD and the cosine similarity give the same order
    A = normalizeRowsL2(A); B = normalizeRowsL2(B);

    N1 = size(A, 1);
    useGPU = canUseGPU();

    if N1 <= blockRows
        [partner, nearest, second] = nearest2UnitVectors(A, B, useGPU);
        return
    end

    numBlocks = ceil(N1 / blockRows);
    parts = cell(numBlocks, 3);

    parfor k = 1:numBlocks
        rows = (k - 1) * blockRows + 1:min(k * blockRows, N1);
        [partner, nearest, second] = nearest2UnitVectors(A(rows, :), B, useGPU); %#ok<PFBNS>
        parts(k, :) = {partner, nearest, second};
    end

    partner = vertcat(parts{:, 1}); nearest = vertcat(parts{:, 2}); second = vertcat(parts{:, 3});
end

function [partner, nearest, second] = nearest2UnitVectors(A, B, useGPU)
    %NEAREST2UNITVECTORS Exact 2-NN of unit vectors on the CPU or the GPU.
    %
    % Syntax
    %   [partner, nearest, second] = nearest2UnitVectors(A, B, useGPU)
    %
    % Description
    %   For unit vectors, ||a - b||^2 = 2 - 2 * (a . b).
    %
    % Inputs
    %   A      - M-by-D unit vectors.
    %   B      - N2-by-D unit vectors.
    %   useGPU - true: compute on the GPU.
    %
    % Outputs
    %   partner         - M-by-1 nearest row of B for each row of A (uint32).
    %   nearest, second - M-by-1 squared distances (SSD).

    arguments
        A (:, :) {mustBeNumeric}
        B (:, :) {mustBeNumeric}
        useGPU (1, 1) logical
    end

    if useGPU, A = gpuArray(A); B = gpuArray(B); end

    similarity = A * B.';
    [best, partner] = max(similarity, [], 2);
    similarity(sub2ind(size(similarity), (1:size(similarity, 1))', partner)) = -inf('single');

    partner = gather(uint32(partner));
    nearest = gather(2 - 2 * best);
    second = gather(2 - 2 * max(similarity, [], 2));
end

function tf = canUseGPU()
    %CANUSEGPU True if a compatible GPU device is available.
    %
    % Syntax
    %   tf = canUseGPU()
    %
    % Outputs
    %   tf - Logical true when a GPU device is available.

    try
        tf = parallel.gpu.GPUDevice.isAvailable;
    catch
        tf = false;
    end
end

function [packed, nBits] = packBits(unpacked01)
    %PACKBITS Pack 0/1 logical/uint8 bits into uint8 bytes per row.
    %
    % Syntax
    %   [packed, nBits] = packBits(unpacked01)
    %
    % Description
    %   Input: N-by-Dbits logical/uint8 with values {0,1}
    %   Output: packed [N x ceil(Dbits/8)] uint8 and the original bit count.
    %
    % Inputs
    %   unpacked01 - N-by-Dbits logical or uint8 with values 0/1.
    %
    % Outputs
    %   packed - N-by-nbytes uint8 packed bytes.
    %   nBits  - Original number of bits per row.

    arguments
        unpacked01 (:, :) {mustBeNumericOrLogical}
    end

    validateattributes(unpacked01, {'logical', 'uint8'}, {'2d', 'nonempty'});
    N = size(unpacked01, 1);
    D = size(unpacked01, 2);
    nbytes = ceil(D / 8);
    packed = zeros(N, nbytes, 'uint8');

    for b = 1:D
        byteIdx = ceil(b / 8);
        bitPos = 8 - mod(b - 1, 8); % MSB-first
        packed(:, byteIdx) = bitor(packed(:, byteIdx), uint8(unpacked01(:, b)) .* uint8(2 ^ (bitPos - 1)));
    end

    nBits = D;
end

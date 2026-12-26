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
    %   ApproxKDBucketSize  - Bucket size of 'kdtree' (default 40).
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

    [isBinary, A, B, nBits] = normalizeInputs(features1, features2);

    if isBinary && (isempty(A) || isempty(B)) % common in images with little detail
        matches = zeros(0, 2, 'uint32'); distance = zeros(0, 1, 'single');
        return
    end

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
        [~, partner, nearest, second] = nearest2HammingExhaustiveSuperfast(A, B, nBits);
    else
        [~, partner, nearest, second] = nearest2HammingExhaustiveOMP(A, B, nBits);
    end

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
        [~, partner, nearest, second] = nearest2SSDExhaustive(A, B);
        return
    end

    switch lower(options.ApproxFloatNNMethod)
        case 'pca2nn'
            search = struct('ApproxNumComponents', 48, 'UsePCA', true, 'BlockRows', 4000, ...
                'UseParfor', true, 'UseGPU', true);
            [~, partner, nearest, second] = nearest2ApproxFloatFast(A, B, search);
            return
        case 'kdtree'
            [~, partner, nearest, second] = nearest2KDTree(A, B, options.ApproxKDBucketSize);
        case 'subsetpdist2'
            [~, partner, nearest, second] = nearest2SubsetPdist2(A, B, 12000);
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

function [idx1, idx2, d1, d2] = nearest2HammingExhaustiveSuperfast(Abytes, Bbytes, nBits)
    %NEAREST2HAMMINGEXHAUSTIVESUPERFAST 2-NN under Hamming for binary features.
    %
    % Syntax
    %   [idx1, idx2, d1, d2] = nearest2HammingExhaustiveSuperfast(Abytes,Bbytes,nBits)
    %
    % Description
    %   Abytes,Bbytes are uint8 packed bit rows; distances are bit counts.
    %
    % Inputs
    %   Abytes - N1-by-nbytes uint8 packed binary descriptors.
    %   Bbytes - N2-by-nbytes uint8 packed binary descriptors.
    %   nBits  - Scalar number of bits per descriptor.
    %
    % Outputs
    %   idx1, idx2 - N1-by-1 idx1 = (1:N1)', idx2 = nearest row of B for each row of A.
    %   d1, d2     - N1-by-1 first and second nearest Hamming distances (bit counts).

    arguments
        Abytes (:, :) uint8
        Bbytes (:, :) uint8
        nBits (1, 1) double {mustBeInteger, mustBePositive}
    end

    [idx2, d1, d2] = nearest2HammingExhaustiveMEX(Abytes, Bbytes);
    idx1 = (1:size(Abytes, 1)).';
    % guard second
    d2(~isfinite(d2) | d2 == 0) = single(ceil(nBits));
end

function [idx1, idx2, d1, d2] = nearest2SSDExhaustive(A, B)
    %NEAREST2SSDEXHAUSTIVE 2-NN under SSD for float descriptors.
    %
    % Syntax
    %   [idx1, idx2, d1, d2] = nearest2SSDExhaustive(A,B)
    %
    % Description
    %   Computes SSD in manageable blocks for memory efficiency.
    %
    % Inputs
    %   A - N1-by-D numeric descriptors.
    %   B - N2-by-D numeric descriptors.
    %
    % Outputs
    %   idx1, idx2 - N1-by-1 idx1 = (1:N1)', idx2 = nearest row of B for each row of A.
    %   d1, d2     - N1-by-1 SSD distances for nearest and second-nearest.

    arguments
        A (:, :) {mustBeNumeric}
        B (:, :) {mustBeNumeric}
    end

    % Compute distances in chunks to control memory
    N1 = size(A, 1);
    N2 = size(B, 1);
    % D = size(A, 2); % not used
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

    idx1 = (1:N1).';
end

function [idx1, idx2, d1, d2] = nearest2SubsetPdist2(A, B, subset)
    %NEAREST2SUBSETPDIST2 Approximate 2-NN via subset + pdist2.
    %
    % Syntax
    %   [idx1, idx2, d1, d2] = nearest2SubsetPdist2(A,B,subset)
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
    %   idx1, idx2 - N1-by-1 idx1 = (1:N1)', idx2 = nearest row of B for each row of A.
    %   d1, d2     - N1-by-1 Euclidean distances to those neighbors.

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

    idx1 = (1:size(A, 1)).';
    idx2 = uint32(candB(I(1, :)).'); % map back into original B
    d1 = D(1, :).';
    d2 = D(2, :).';
end

function [idx1, idx2, d1, d2] = nearest2KDTree(A, B, bucketSize)
    %NEAREST2KDTREE KD-tree based 2-NN for float descriptors.
    %
    % Syntax
    %   [idx1, idx2, d1, d2] = nearest2KDTree(A,B,bucketSize)
    %
    % Description
    %   Returns Euclidean distances; caller may square for SSD.
    %
    % Inputs
    %   A - N1-by-D numeric descriptors.
    %   B - N2-by-D numeric descriptors.
    %   bucketSize - Integer BucketSize passed to createns.
    %
    % Outputs
    %   idx1, idx2 - N1-by-1 idx1 = (1:N1)', idx2 = nearest row of B for each row of A.
    %   d1, d2     - N1-by-1 Euclidean distances to first and second neighbors.

    arguments
        A (:, :) {mustBeNumeric}
        B (:, :) {mustBeNumeric}
        bucketSize (1, 1) double {mustBeInteger, mustBePositive}
    end

    idx1 = (1:size(A, 1)).';

    % Primary: KD-tree with BucketSize
    Mdl = createns(B, 'NSMethod', 'kdtree', 'Distance', 'euclidean', 'BucketSize', bucketSize);
    [nbrIdx, nbrDist] = knnsearch(Mdl, A, 'K', 2); % Euclidean distances

    idx2 = uint32(nbrIdx(:, 1));
    d1 = nbrDist(:, 1);
    d2 = nbrDist(:, 2);

end

function [idx1, idx2, dBest, dSecond] = nearest2ApproxFloatFast(A, B, opts)
    %NEAREST2APPROXFLOATFAST Fast approximate 2-NN for float descriptors.
    %
    % Syntax
    %   [idx1, idx2, dBest, dSecond] = nearest2ApproxFloatFast(A,B,opts)
    %
    % Description
    %   Strategy: optional PCA, L2-normalize, block GEMM, then take top-2.
    %   opts fields (defaults shown):
    %     .ApproxNumComponents  (48)
    %     .UsePCA               (true)
    %     .BlockRows            (4000)
    %     .UseParfor            (true)
    %     .UseGPU               (false)
    %
    % Inputs
    %   A    - N1-by-D numeric descriptors.
    %   B    - N2-by-D numeric descriptors.
    %   opts - Options struct (fields described above).
    %
    % Outputs
    %   idx1, idx2 - N1-by-1 idx1 = (1:N1)', idx2 = nearest row of B for each row of A.
    %   dBest, dSecond - N1-by-1 SSD between unit vectors, nearest and second nearest.

    arguments
        A (:, :) {mustBeNumeric}
        B (:, :) {mustBeNumeric}
        opts (1, 1) struct
    end

    if ~isfield(opts, 'ApproxNumComponents'), opts.ApproxNumComponents = 48; end
    if ~isfield(opts, 'UsePCA'), opts.UsePCA = true; end
    if ~isfield(opts, 'BlockRows'), opts.BlockRows = 4000; end
    if ~isfield(opts, 'UseParfor'), opts.UseParfor = true; end
    if ~isfield(opts, 'UseGPU'), opts.UseGPU = false; end

    % -------- 0) cast to single --------
    A = single(A); B = single(B);

    % -------- 1) PCA (on B), then project A with same basis ------
    if opts.UsePCA && size(A, 2) > opts.ApproxNumComponents
        % center B, compute PCA basis
        muB = mean(B, 1, 'omitnan');
        [coeff, ~, ~, ~, ~, ~] = pca(bsxfun(@minus, B, muB), ...
            'NumComponents', opts.ApproxNumComponents);
        B = bsxfun(@minus, B, muB) * coeff;
        A = bsxfun(@minus, A, muB) * coeff;
    end

    % -------- 2) L2 normalize (so SSD ranking == cos-sim ranking) ------
    A = bsxfun(@rdivide, A, sqrt(sum(A .^ 2, 2)) + eps('single'));
    B = bsxfun(@rdivide, B, sqrt(sum(B .^ 2, 2)) + eps('single'));

    N1 = size(A, 1);
    idx1 = (1:N1).';
    idx2 = zeros(N1, 1, 'uint32');
    dBest = inf(N1, 1, 'single');
    dSecond = inf(N1, 1, 'single');

    blk = opts.BlockRows;
    nBlocks = ceil(N1 / blk);

    useGPU = opts.UseGPU && canUseGPU();
    usePar = opts.UseParfor && (nBlocks > 1);

    if usePar
        % parallel over blocks
        idx2Parts = cell(nBlocks, 1);
        dBestParts = cell(nBlocks, 1);
        dSecParts = cell(nBlocks, 1);

        parfor bi = 1:nBlocks
            s = (bi - 1) * blk + 1; e = min(bi * blk, N1);
            [idx2Parts{bi}, dBestParts{bi}, dSecParts{bi}] = doBlock(A(s:e, :), B, useGPU);
        end

        idx2 = vertcat(idx2Parts{:});
        dBest = vertcat(dBestParts{:});
        dSecond = vertcat(dSecParts{:});

    else

        for s = 1:blk:N1
            e = min(s + blk - 1, N1);
            [idx2(s:e), dBest(s:e), dSecond(s:e)] = doBlock(A(s:e, :), B, useGPU);
        end

    end

end

% convert cosine similarity to SSD on unit vectors:
%   ||a-b||^2 = 2 - 2*(a·b)
function [idBlock, d1Block, d2Block] = doBlock(Ablk, Bfull, useGPUflag)
    %DOBLOCK Helper to compute 2-NN for a block, CPU or GPU path.
    %
    % Syntax
    %   [idBlock, d1Block, d2Block] = doBlock(Ablk,Bfull,useGPUflag)
    %
    % Inputs
    %   Ablk      - M-by-D block of descriptors from A.
    %   Bfull     - N2-by-D full B matrix
    %   useGPUflag- logical flag: compute on GPU if true.
    %
    % Outputs
    %   idBlock   - M-by-1 indices of nearest neighbor in Bfull (uint32).
    %   d1Block   - M-by-1 first neighbor distance (converted metric).
    %   d2Block   - M-by-1 second neighbor distance.

    arguments
        Ablk (:, :) {mustBeNumeric}
        Bfull (:, :) {mustBeNumeric}
        useGPUflag (1, 1) logical
    end

    if useGPUflag
        GA = gpuArray(Ablk);
        GB = gpuArray(Bfull);
        G = GA * GB.'; % rows-by-N2 cosine sim
        % top-2 along 2nd dimension
        [sim1, id1] = max(G, [], 2);
        G(sub2ind(size(G), (1:size(G, 1))', id1)) = -inf('single');
        [sim2, ~] = max(G, [], 2);
        idBlock = gather(uint32(id1));
        d1Block = gather(single(2 - 2 * sim1));
        d2Block = gather(single(2 - 2 * sim2));
    else
        G = Ablk * Bfull.'; % BLAS sgemm, multi-threaded
        [sim1, id1] = max(G, [], 2);
        G(sub2ind(size(G), (1:size(G, 1))', id1)) = -inf('single');
        [sim2, ~] = max(G, [], 2);
        idBlock = uint32(id1);
        d1Block = single(2 - 2 * sim1);
        d2Block = single(2 - 2 * sim2);
    end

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

function [idx1, idx2, d1, d2] = nearest2HammingExhaustiveOMP(Abytes, Bbytes, nBits)
    %NEAREST2HAMMINGEXHAUSTIVEOMP 2-NN under Hamming on several threads (OpenMP).
    %
    % Syntax
    %   [idx1, idx2, d1, d2] = nearest2HammingExhaustiveOMP(Abytes, Bbytes, nBits)
    %
    % Inputs
    %   Abytes - N1-by-nbytes uint8 packed binary descriptors.
    %   Bbytes - N2-by-nbytes uint8 packed binary descriptors.
    %   nBits  - Number of bits per descriptor.
    %
    % Outputs
    %   idx1, idx2 - N1-by-1 idx1 = (1:N1)', idx2 = nearest row of B for each row of A.
    %   d1, d2     - N1-by-1 first and second nearest Hamming distances (bit counts).

    arguments
        Abytes (:, :) uint8
        Bbytes (:, :) uint8
        nBits (1, 1) double {mustBeInteger, mustBePositive}
    end

    [idx2, d1, d2] = nearest2HammingExhaustiveOMPMEX(Abytes, Bbytes);
    idx1 = (1:size(Abytes, 1)).';
    d2(~isfinite(d2) | d2 == 0) = single(ceil(nBits));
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

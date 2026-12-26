function [model, inliers, isFound] = estimateTransformationRANSAC(matchedPoints1, matchedPoints2, transformType, options)
    %ESTIMATETRANSFORMATIONRANSAC Robust 2-D transform estimation using RANSAC.
    %
    % Syntax
    %   [model, inliers, isFound] = estimateTransformationRANSAC(matchedPoints1, matchedPoints2, transformType)
    %   [model, inliers, isFound] = estimateTransformationRANSAC(matchedPoints1, matchedPoints2, transformType, options)
    %
    % Description
    %   Estimates a geometric transformation between matched 2-D point sets with
    %   RANSAC and model-specific minimal samples. The trials are computed in
    %   batches, one matrix page per trial, and are then judged one after another
    %   as in a plain RANSAC loop.
    %
    % Inputs
    %   matchedPoints1 - M-by-2 double array of [x y] points (source).
    %   matchedPoints2 - M-by-2 double array of [x y] points (destination).
    %   transformType  - Char/string: 'translation'|'rigid'|'similarity'|'affine'|'projective'.
    %   options        - Optional struct (input.verification) with the fields:
    %                    - maxDistance (scalar pixels) - Inlier threshold.
    %                    - confidence (0-100)          - Desired confidence (%).
    %                    - maxTrials (integer)         - Max RANSAC trials.
    %                    Without it, they are 2 pixels, 99.9 % and 500.
    %
    % Outputs
    %   model   - 3-by-3 homogeneous transform matrix, maps matchedPoints1 to
    %             matchedPoints2; [] if none was found.
    %   inliers - M-by-1 logical vector marking inlier correspondences.
    %   isFound - Logical flag indicating if a valid model was found.
    %
    % Notes
    %   - Minimal sample size depends on the model: 1 (translation), 2 (rigid/similarity),
    %     3 (affine), 4 (projective).
    %   - The number of trials is lowered as the best inlier ratio rises.
    %   - Samples without a valid model are not counted as trials, but at most
    %     10 * maxTrials of them are drawn.
    %   - The final model is refitted to all inliers.
    %   - Uses normalized DLT for projective, normalized least squares for affine and
    %     the median displacement for translation.
    %
    % See also: estimateTransformationMLESAC, imageMatching

    arguments
        matchedPoints1 (:, 2) double
        matchedPoints2 (:, 2) double
        transformType {mustBeTextScalar}
        options (1, 1) struct = struct('maxDistance', 2, 'confidence', 99.9, 'maxTrials', 500)
    end

    numPoints = size(matchedPoints1, 1);

    if size(matchedPoints2, 1) ~= numPoints
        error('estimateTransformationRANSAC:PointCountMismatch', 'matchedPoints1 and matchedPoints2 must have the same number of rows.');
    end

    % Suppress warnings about matrix singularity, and restore the previous
    % warning state when the function exits
    warnState = warning;
    cleanupObj = onCleanup(@() warning(warnState));
    warning('off', 'MATLAB:singularMatrix');
    warning('off', 'MATLAB:nearlySingularMatrix');

    type = lower(char(transformType));
    minPoints = minimalSampleSize(type);
    model = [];
    inliers = false(numPoints, 1);
    isFound = false;
    if numPoints < minPoints, return, end

    maxTrials = options.maxTrials;
    maxSkipped = 10 * maxTrials;
    maxBatch = max(16, min(256, floor(5e5 / numPoints))); % keeps the residuals in the CPU cache
    batchSize = min(32, maxBatch);                        % good pairs need only a few trials
    trial = 1;
    skipped = 0;
    bestCount = 0;
    bestError = inf;

    while trial <= maxTrials && skipped < maxSkipped

        % Compute a batch of trials
        batchSize = min(batchSize, max(16, maxTrials - trial + 1));
        [H, isValid] = sampleModels(matchedPoints1, matchedPoints2, type, minPoints, batchSize);
        errors = transferErrors(H, matchedPoints1, matchedPoints2, type);
        isInlier = errors < options.maxDistance;
        counts = sum(isInlier, 1);

        % Judge them in the order in which they were drawn
        for b = 1:batchSize
            if trial > maxTrials || skipped >= maxSkipped, break, end

            if ~isValid(b)
                skipped = skipped + 1;
                continue
            end

            trial = trial + 1;
            if counts(b) < max(minPoints, bestCount), continue, end
            current = isInlier(:, b);
            meanError = mean(errors(current, b));

            if (counts(b) > bestCount || meanError < bestError) && ~isDegenerate(matchedPoints1(current, :), type)
                model = H(:, :, b);
                inliers = current;
                bestCount = counts(b);
                bestError = meanError;
                maxTrials = min(maxTrials, ceil(log(1 - options.confidence / 100) / ...
                    log(1 - (bestCount / numPoints) ^ minPoints)));
            end

        end

        batchSize = min(2 * batchSize, maxBatch);
    end

    isFound = bestCount >= minPoints;
    if ~isFound, return, end

    % Refit the model to all inliers, and keep it if it is valid
    [refined, isValid] = fitModel(matchedPoints1(inliers, :), matchedPoints2(inliers, :), type);

    if isValid
        current = transferErrors(refined, matchedPoints1, matchedPoints2, type) < options.maxDistance;

        if nnz(current) >= minPoints && ~isDegenerate(matchedPoints1(current, :), type)
            model = refined;
            inliers = current;
        end

    end

end

%--------------------------------------------------------------------------
% Trials
%--------------------------------------------------------------------------
function [H, isValid] = sampleModels(pts1, pts2, type, minPoints, numModels)
    %SAMPLEMODELS Fit models to random minimal samples.
    %
    % Syntax
    %   [H, isValid] = sampleModels(pts1, pts2, type, minPoints, numModels)
    %
    % Inputs
    %   pts1, pts2 - N-by-2 matched points.
    %   type       - Transform type in lower case.
    %   minPoints  - Number of matches per sample.
    %   numModels  - Number of samples B.
    %
    % Outputs
    %   H       - 3-by-3-by-B transforms; identity for samples without a model.
    %   isValid - 1-by-B logical, false for samples without a model.

    arguments
        pts1 (:, 2) double
        pts2 (:, 2) double
        type {mustBeTextScalar}
        minPoints (1, 1) double
        numModels (1, 1) double
    end

    samples = zeros(minPoints, numModels);

    for b = 1:numModels
        samples(:, b) = randperm(size(pts1, 1), minPoints);
    end

    toPages = @(pts) permute(reshape(pts(samples, :), minPoints, numModels, 2), [1 3 2]);
    [H, isValid] = fitModel(toPages(pts1), toPages(pts2), type);
end

function [H, isValid] = fitModel(pts1, pts2, type)
    %FITMODEL Fit one transform to each page of matched points.
    %
    % Syntax
    %   [H, isValid] = fitModel(pts1, pts2, type)
    %
    % Inputs
    %   pts1, pts2 - N-by-2-by-B matched points.
    %   type       - Transform type in lower case.
    %
    % Outputs
    %   H       - 3-by-3-by-B transforms; identity where no valid model exists.
    %   isValid - 1-by-B logical: H is finite and can be inverted.

    arguments
        pts1 (:, 2, :) double
        pts2 (:, 2, :) double
        type {mustBeTextScalar}
    end

    numModels = size(pts1, 3);

    if strcmp(type, 'projective')
        H = estimateHomography(pts1, pts2);
    else
        H = nan(3, 3, numModels);
        estimators = struct('affine', @estimateAffine, 'similarity', @estimateSimilarity, ...
            'rigid', @estimateRigid, 'translation', @estimateTranslation);

        for b = 1:numModels
            try
                H(:, :, b) = estimators.(type)(pts1(:, :, b), pts2(:, :, b));
            catch
                % Coincident points: stays NaN, which is not valid
            end
        end

    end

    isValid = reshape(all(isfinite(H), [1 2]), 1, []);

    for b = find(isValid)
        isValid(b) = rcond(H(:, :, b)) > eps && abs(det(H(:, :, b))) > eps;
    end

    H(:, :, ~isValid) = repmat(eye(3), 1, 1, nnz(~isValid));
end

function errors = transferErrors(H, pts1, pts2, type)
    %TRANSFERERRORS Residuals of all matches for each transform.
    %
    % Syntax
    %   errors = transferErrors(H, pts1, pts2, type)
    %
    % Inputs
    %   H          - 3-by-3-by-B transforms.
    %   pts1, pts2 - N-by-2 matched points.
    %   type       - Transform type in lower case.
    %
    % Outputs
    %   errors - N-by-B residuals in pixels: symmetric transfer error for
    %            'projective', distance in image 2 otherwise. Inf: invalid.

    arguments
        H (3, 3, :) double
        pts1 (:, 2) double
        pts2 (:, 2) double
        type {mustBeTextScalar}
    end

    squared = squaredDistances(H, pts1, pts2);

    if strcmp(type, 'projective')
        squared = squared + squaredDistances(pagemldivide(H, eye(3)), pts2, pts1);
    end

    errors = sqrt(squared);
    errors(~isfinite(errors)) = inf;
end

function squared = squaredDistances(H, from, to)
    %SQUAREDDISTANCES Squared distances between transformed and matched points.
    %
    % Syntax
    %   squared = squaredDistances(H, from, to)
    %
    % Inputs
    %   H    - 3-by-3-by-B transforms.
    %   from - N-by-2 points to transform.
    %   to   - N-by-2 matched points.
    %
    % Outputs
    %   squared - N-by-B squared distances.

    arguments
        H (3, 3, :) double
        from (:, 2) double
        to (:, 2) double
    end

    % Rows of all transforms as columns: one matrix product per coordinate
    from = [from, ones(size(from, 1), 1)];
    x = from * reshape(H(1, :, :), 3, []);
    y = from * reshape(H(2, :, :), 3, []);
    w = from * reshape(H(3, :, :), 3, []);
    squared = (x ./ w - to(:, 1)) .^ 2 + (y ./ w - to(:, 2)) .^ 2;
end

%--------------------------------------------------------------------------
% Transformation estimation functions
%--------------------------------------------------------------------------
function H = estimateHomography(pts1, pts2)
    %ESTIMATEHOMOGRAPHY Estimate projective transforms with the normalized DLT.
    %
    % Syntax
    %   H = estimateHomography(pts1, pts2)
    %
    % Inputs
    %   pts1 - N-by-2-by-B source points.
    %   pts2 - N-by-2-by-B destination points.
    %
    % Outputs
    %   H    - 3-by-3-by-B homography matrices; NaN for coincident points.

    arguments
        pts1 (:, 2, :) double
        pts2 (:, 2, :) double
    end

    [pts1, T1] = normalizePoints(pts1);
    [pts2, T2] = normalizePoints(pts2);

    x = pts1(:, 1, :); y = pts1(:, 2, :);
    u = pts2(:, 1, :); v = pts2(:, 2, :);
    one = ones(size(x)); zero = zeros(size(x));

    A = [-x, -y, -one, zero, zero, zero, x .* u, y .* u, u;
         zero, zero, zero, -x, -y, -one, x .* v, y .* v, v];

    isBad = ~all(isfinite(A), [1 2]); % svd stops with an error on NaN
    A(:, :, isBad) = 0;

    % The last right singular vector. With less than 9 rows, the economy size
    % does not contain it
    if size(A, 1) < 9
        [~, ~, V] = pagesvd(A);
    else
        [~, ~, V] = pagesvd(A, 'econ');
    end

    H = pagetranspose(reshape(V(:, end, :) ./ V(end, end, :), 3, 3, []));
    H = pagemtimes(pagemldivide(T2, H), T1); % undo the normalization
    H(:, :, isBad) = NaN;
end

function H = estimateAffine(pts1, pts2)
    %ESTIMATEAFFINE Estimate 2-D affine transform using normalized least squares.
    %
    % Syntax
    %   H = estimateAffine(pts1, pts2)
    %
    % Inputs
    %   pts1 - N-by-2 source points.
    %   pts2 - N-by-2 destination points.
    %
    % Outputs
    %   H    - 3-by-3 affine transform matrix.

    arguments
        pts1 (:, 2) double
        pts2 (:, 2) double
    end

    % Affine estimation using normalized least squares
    [pts1_norm, T1] = normalizePoints(pts1);
    [pts2_norm, T2] = normalizePoints(pts2);

    n = size(pts1_norm, 1);
    x = pts1_norm(:, 1); y = pts1_norm(:, 2);
    u = pts2_norm(:, 1); v = pts2_norm(:, 2);

    % Build the design matrix A
    A = [
         x, y, ones(n, 1), zeros(n, 3);
         zeros(n, 3), x, y, ones(n, 1)
         ];

    b = [u; v];

    % Solve using SVD for better numerical stability
    [U, S, V] = svd(A, 'econ'); % Use economy size SVD

    % Apply condition number threshold
    s = diag(S);
    cond_threshold = 1e-10;
    s(s < cond_threshold * s(1)) = 0;
    s_inv = zeros(size(s));
    s_inv(s > 0) = 1 ./ s(s > 0);

    % Solve the system with proper dimensions
    h = V * (diag(s_inv) * (U' * b));

    % Construct affine matrix
    H_norm = [
              h(1), h(2), h(3);
              h(4), h(5), h(6);
              0, 0, 1
              ];

    % Denormalize
    H = T2 \ H_norm * T1;

    % Ensure exact affine form
    H(3, 1:2) = 0;
    H(3, 3) = 1;
end

function H = estimateSimilarity(pts1, pts2)
    %ESTIMATESIMILARITY Estimate similarity transform (scale, rotation, translation).
    %
    % Syntax
    %   H = estimateSimilarity(pts1, pts2)
    %
    % Inputs
    %   pts1 - N-by-2 source points.
    %   pts2 - N-by-2 destination points.
    %
    % Outputs
    %   H    - 3-by-3 similarity transform matrix.

    arguments
        pts1 (:, 2) double
        pts2 (:, 2) double
    end

    % Similarity estimation with improved normalization and constraints
    [pts1_norm, T1] = normalizePoints(pts1);
    [pts2_norm, T2] = normalizePoints(pts2);

    % Center points
    centroid1 = mean(pts1_norm);
    centroid2 = mean(pts2_norm);

    pts1_centered = bsxfun(@minus, pts1_norm, centroid1);
    pts2_centered = bsxfun(@minus, pts2_norm, centroid2);

    % Compute optimal rotation
    [U, ~, V] = svd(pts2_centered' * pts1_centered);
    R = U * [1 0; 0 det(U * V')] * V';

    % Compute scale using multiple methods and take median
    scales = [];
    % Method 1: Frobenius norm ratio
    scales(1) = norm(pts2_centered, 'fro') / norm(pts1_centered, 'fro');
    % Method 2: Point-wise scale ratios
    pts1_norm_centered = sqrt(sum(pts1_centered .^ 2, 2));
    pts2_norm_centered = sqrt(sum(pts2_centered .^ 2, 2));
    valid_ratios = pts1_norm_centered > 1e-10;

    if any(valid_ratios)
        point_scales = pts2_norm_centered(valid_ratios) ./ pts1_norm_centered(valid_ratios);
        scales(2) = median(point_scales);
    end

    % Take median of scales
    s = median(scales);

    % Compute translation
    t = centroid2' - s * R * centroid1';

    % Construct similarity transform
    H_norm = [s * R, t; 0 0 1];
    H = T2 \ H_norm * T1;

    % Ensure exact similarity form
    H(3, 1:2) = 0;
    H(3, 3) = 1;
end

function H = estimateRigid(pts1, pts2)
    %ESTIMATERIGID Estimate rigid transform (rotation + translation).
    %
    % Syntax
    %   H = estimateRigid(pts1, pts2)
    %
    % Inputs
    %   pts1 - N-by-2 source points.
    %   pts2 - N-by-2 destination points.
    %
    % Outputs
    %   H    - 3-by-3 rigid transform matrix.

    arguments
        pts1 (:, 2) double
        pts2 (:, 2) double
    end

    % Rigid transform estimation with improved robustness
    [pts1_norm, T1] = normalizePoints(pts1);
    [pts2_norm, T2] = normalizePoints(pts2);

    % Center points
    centroid1 = mean(pts1_norm);
    centroid2 = mean(pts2_norm);

    pts1_centered = bsxfun(@minus, pts1_norm, centroid1);
    pts2_centered = bsxfun(@minus, pts2_norm, centroid2);

    % Compute optimal rotation with additional checks
    [U, S, V] = svd(pts2_centered' * pts1_centered);

    % Two points are always on a line (second singular value 0), but they still
    % define the rotation. Only coincident points don't
    singular_values = diag(S);

    if singular_values(1) < eps
        R = eye(2);
    else
        R = U * [1 0; 0 det(U * V')] * V';
    end

    % Ensure exact orthogonality
    [Ur, ~, Vr] = svd(R);
    R = Ur * Vr';

    % Compute translation
    t = centroid2' - R * centroid1';

    % Construct rigid transform
    H_norm = [R, t; 0 0 1];
    H = T2 \ H_norm * T1;

    % Ensure exact rigid form
    H(3, 1:2) = 0;
    H(3, 3) = 1;
end

function H = estimateTranslation(pts1, pts2)
    %ESTIMATETRANSLATION Estimate pure translation using median displacement.
    %
    % Syntax
    %   H = estimateTranslation(pts1, pts2)
    %
    % Inputs
    %   pts1 - N-by-2 source points.
    %   pts2 - N-by-2 destination points.
    %
    % Outputs
    %   H    - 3-by-3 translation transform matrix.

    arguments
        pts1 (:, 2) double
        pts2 (:, 2) double
    end

    % Translation estimation without normalization for large scale translations
    translations = pts2 - pts1;

    % Use median for robustness, separate for x and y
    tx = median(translations(:, 1));
    ty = median(translations(:, 2));

    % Build transformation matrix
    H = [1, 0, tx;
         0, 1, ty;
         0, 0, 1];
end

%--------------------------------------------------------------------------
% Helper functions
%--------------------------------------------------------------------------
function isDegen = isDegenerate(points, type)
    %ISDEGENERATE Detect points on a line, which do not define the model.
    %
    % Syntax
    %   isDegen = isDegenerate(points, type)
    %
    % Inputs
    %   points - N-by-2 points.
    %   type   - Transform type in lower case. Only 'projective' and 'affine' need
    %            points that are not on a line.
    %
    % Outputs
    %   isDegen - Logical true if the points are degenerate for the model.

    arguments
        points (:, 2) double
        type {mustBeTextScalar}
    end

    isDegen = false;

    if ismember(type, {'projective', 'affine'})
        s = svd(points - mean(points, 1), 'econ');
        isDegen = s(2) / s(1) < 1e-3;
    end

end

function [points, T] = normalizePoints(points)
    %NORMALIZEPOINTS Normalize 2-D points for numerical stability.
    %
    % Syntax
    %   [points, T] = normalizePoints(points)
    %
    % Inputs
    %   points - N-by-2-by-B points.
    %
    % Outputs
    %   points - N-by-2-by-B points with centroid 0 and mean distance 1.
    %   T      - 3-by-3-by-B normalization matrices.

    arguments
        points (:, 2, :) double
    end

    centroid = mean(points, 1);
    scale = 1 ./ mean(sqrt(sum((points - centroid) .^ 2, 2)), 1);
    points = scale .* points - scale .* centroid;

    T = zeros(3, 3, size(points, 3));
    T(1, 1, :) = scale;
    T(2, 2, :) = scale;
    T(3, 3, :) = 1;
    T(1:2, 3, :) = permute(-scale .* centroid, [2 1 3]);
end

function minPoints = minimalSampleSize(type)
    %MINIMALSAMPLESIZE Number of matches that define a transform.
    %
    % Syntax
    %   minPoints = minimalSampleSize(type)
    %
    % Inputs
    %   type - Transform type in lower case.
    %
    % Outputs
    %   minPoints - Number of matches.

    arguments
        type {mustBeTextScalar}
    end

    switch type
        case 'projective', minPoints = 4;
        case 'affine', minPoints = 3;
        case {'similarity', 'rigid'}, minPoints = 2;
        case 'translation', minPoints = 1;
        otherwise, error('estimateTransformationRANSAC:Type', 'Unknown transform type: %s', type);
    end

end

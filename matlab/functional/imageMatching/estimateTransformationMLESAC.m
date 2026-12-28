function [tform, inlierIdx, isFound] = estimateTransformationMLESAC(points1, points2, transformationType, options)
    %ESTIMATETRANSFORMATIONMLESAC Robust 2-D transform estimation using MLESAC.
    %
    % Syntax
    %   [tform, inlierIdx, isFound] = estimateTransformationMLESAC(points1, points2, transformationType)
    %   [tform, inlierIdx, isFound] = estimateTransformationMLESAC(points1, points2, transformationType, options)
    %
    % Description
    %   Estimates a geometric transformation between matched 2-D point sets using
    %   MLESAC (Maximum Likelihood Estimation SAmple Consensus). Supports
    %   transformation types: 'translation', 'rigid', 'similarity', 'affine',
    %   and 'projective'. Returns the estimated transform matrix, logical inlier
    %   mask, and a flag indicating whether a valid model was found.
    %
    % Inputs
    %   points1            - M-by-2 array of [x y] coordinates in image 1.
    %   points2            - M-by-2 array of [x y] coordinates in image 2 (matched to points1).
    %   transformationType - Char/string: 'translation' | 'rigid' | 'similarity' | 'affine' | 'projective'.
    %   options            - Optional struct (input.verification) overriding defaults, with the fields:
    %                        - maxDistance (scalar)        - Inlier threshold (pixels, default 2).
    %                        - confidence (0-100)          - Desired confidence (%, default 99.9).
    %                        - maxTrials (integer)         - Max MLESAC iterations (default 1000).
    %
    % Outputs
    %   tform     - 3-by-3 homogeneous transform matrix, maps points1 to points2;
    %               [] if no valid model was found.
    %   inlierIdx - M-by-1 logical vector, true where matches are deemed inliers.
    %   isFound   - Logical flag indicating a valid model was found.
    %
    % Notes
    %   - The final model is always refitted to all inliers.
    %   - At most 10000 invalid models are skipped.
    %   - The minimal sample size depends on the model: 1 (translation),
    %     2 (rigid/similarity), 3 (affine), 4 (projective).
    %
    % See also: estimateTransformationRANSAC, imageMatching, estgeotform2d

    arguments
        points1 (:, 2) double
        points2 (:, 2) double
        transformationType {mustBeMember(transformationType, {'translation', 'rigid', 'similarity', 'affine', 'projective'})}
        options (1, 1) struct = struct()
    end

    % Validate consistency
    if size(points1, 1) ~= size(points2, 1)
        error('estimateTransformationMLESAC:PointCountMismatch', 'points1 and points2 must have the same number of rows.');
    end

    % Defaults, replaced by the settings that options contains
    settings = struct('maxDistance', 2, 'confidence', 99.9, 'maxTrials', 1000);

    for name = intersect(fieldnames(settings), fieldnames(options))'
        settings.(name{1}) = options.(name{1});
    end

    % Model fitting function, error function and minimum number of matches
    measureError = @evaluateTransform2d;

    switch transformationType
        case 'translation'
            fitModel = @estimateTranslation; settings.sampleSize = 1;
            measureError = @evaluateTranslation2d;
        case 'rigid'
            fitModel = @estimateRigid; settings.sampleSize = 2;
        case 'similarity'
            fitModel = @estimateSimilarity; settings.sampleSize = 2;
        case 'affine'
            fitModel = @estimateAffine; settings.sampleSize = 3;
        case 'projective'
            fitModel = @estimateHomography; settings.sampleSize = 4;
    end

    [isFound, tform, inlierIdx] = mlesac(cat(3, points1, points2), settings, fitModel, measureError);
end

%--------------------------------------------------------------------------
% MLESAC estimation
%--------------------------------------------------------------------------
function [isFound, bestModel, inliers] = mlesac(points, settings, fitModel, measureError)
    %MLESAC Robust model fitting via Maximum Likelihood Estimation SAmple Consensus.
    %
    % Syntax
    %   [isFound, bestModel, inliers] = mlesac(points, settings, fitModel, measureError)
    %
    % Description
    %   Fits models to random minimal samples and keeps the one with the smallest
    %   sum of errors, where each error is limited to maxDistance. The number of
    %   trials drops as the share of inliers grows. The best model is refitted to
    %   its inliers.
    %
    % Inputs
    %   points       - M-by-2-by-2 matched points; points(:, :, 1) and (:, :, 2) are
    %                  the [x y] points of view 1 and 2.
    %   settings     - Struct with the fields sampleSize, maxDistance, confidence and
    %                  maxTrials.
    %   fitModel     - Function handle: tform = fitModel(points).
    %   measureError - Function handle: distance = measureError(tform, points).
    %
    % Outputs
    %   isFound   - True if a valid model was found with sufficient inliers.
    %   bestModel - 3-by-3 transform, [] if no sample gave a valid one.
    %   inliers   - M-by-1 logical vector of inlier flags.
    %
    % References
    %   P. H. S. Torr and A. Zisserman, "MLESAC: A New Robust Estimator with
    %   Application to Estimating Image Geometry," Computer Vision and Image
    %   Understanding, 2000.

    % Copyright 2015-2022 The MathWorks, Inc.

    arguments
        points (:, 2, 2) double
        settings (1, 1) struct
        fitModel (1, 1) function_handle
        measureError (1, 1) function_handle
    end

    threshold = settings.maxDistance;
    numPoints = size(points, 1);
    numTrials = int32(settings.maxTrials);
    maxSkipped = 10000; % samples without a valid model
    trial = 1; skipped = 0;

    bestLoss = threshold * numPoints;
    bestModel = [];
    inliers = false(numPoints, 1);

    while trial <= numTrials && skipped < maxSkipped
        sample = randperm(numPoints, settings.sampleSize);
        model = fitModel(points(sample, :, :));

        if ~all(isfinite(model(:)))
            skipped = skipped + 1;
            continue
        end

        trial = trial + 1;
        distance = measureError(model, points);
        distance(distance > threshold) = threshold; % NaN stays and rejects the model
        loss = sum(distance);

        if loss < bestLoss
            bestLoss = loss;
            bestModel = model;
            inliers = distance < threshold;
            numTrials = min(numTrials, vision.internal.ransac.computeLoopNumber( ...
                settings.sampleSize, settings.confidence, numPoints, sum(inliers)));
        end

    end

    isFound = sum(inliers) >= settings.sampleSize;

    if isFound
        bestModel = fitModel(points(inliers, :, :));
        inliers = measureError(bestModel, points) < threshold;
        isFound = all(isfinite(bestModel(:))) && any(inliers);
    end

    if ~isFound, inliers = false(numPoints, 1); end
end

%--------------------------------------------------------------------------
% Transformation estimation functions
%--------------------------------------------------------------------------
% Homography transformation matrix
function T = estimateHomography(points)
    %ESTIMATEHOMOGRAPHY Estimate 3-by-3 projective transform (homography) via DLT.
    %
    % Syntax
    %   T = estimateHomography(points)
    %
    % Inputs
    %   points - M-by-2-by-2 matched points array.
    %
    % Outputs
    %   T      - 3-by-3 homography matrix mapping points1 -> points2.

    arguments
        points (:, 2, 2) double
    end

    [points1, normMatrix1] = normalizePoints(points(:, :, 1));
    [points2, normMatrix2] = normalizePoints(points(:, :, 2));

    % Get points
    numPts = size(points1, 1);
    p1x = points1(:, 1);
    p1y = points1(:, 2);
    p2x = points2(:, 1);
    p2y = points2(:, 2);

    % DLT contraints
    constraints = zeros(2 * numPts, 9, 'like', points);
    constraints(1:2:2 * numPts, :) = [zeros(numPts, 3), -points1, ...
                                          -ones(numPts, 1), p1x .* p2y, p1y .* p2y, p2y];
    constraints(2:2:2 * numPts, :) = [points1, ones(numPts, 1), ...
                                          zeros(numPts, 3), -p1x .* p2x, -p1y .* p2x, -p2x];

    % SVD
    [~, ~, V] = svd(constraints, 0);
    h = V(:, end);
    T = reshape(h, [3, 3])' / h(9);

    % Denormalize
    T = denormalizeTform(T, normMatrix1, normMatrix2);
end

%--------------------------------------------------------------------------
% Affine transformation matrix
function T = estimateAffine(points)
    %ESTIMATEAFFINE Estimate 2-D affine transform using normalized DLT.
    %
    % Syntax
    %   T = estimateAffine(points)
    %
    % Inputs
    %   points - M-by-2-by-2 matched points array.
    %
    % Outputs
    %   T      - 3-by-3 affine transform matrix.

    arguments
        points (:, 2, 2) double
    end

    [points1, normMatrix1] = normalizePoints(points(:, :, 1));
    [points2, normMatrix2] = normalizePoints(points(:, :, 2));

    numPts = size(points1, 1);
    constraints = zeros(2 * numPts, 7, 'like', points);
    constraints(1:2:2 * numPts, :) = [zeros(numPts, 3), -points1, ...
                                          -ones(numPts, 1), points2(:, 2)];
    constraints(2:2:2 * numPts, :) = [points1, ones(numPts, 1), ...
                                          zeros(numPts, 3), -points2(:, 1)];

    [~, ~, V] = svd(constraints, 0);
    h = V(:, end);
    T = eye(3, 'like', points);
    T(1:2, :) = reshape(h(1:6), [3, 2])' / h(7);
    T = denormalizeTform(T, normMatrix1, normMatrix2);
end

%--------------------------------------------------------------------------
% Similarity transformation matrix
function T = estimateSimilarity(points)
    %ESTIMATESIMILARITY Estimate 2-D similarity transform (rotation, scale, translation).
    %
    % Syntax
    %   T = estimateSimilarity(points)
    %
    % Inputs
    %   points - M-by-2-by-2 matched points array.
    %
    % Outputs
    %   T      - 3-by-3 similarity transform matrix.

    arguments
        points (:, 2, 2) double
    end

    [points1, normMatrix1] = normalizePoints(points(:, :, 1));
    [points2, normMatrix2] = normalizePoints(points(:, :, 2));

    numPts = size(points1, 1);
    constraints = zeros(2 * numPts, 5, 'like', points);
    constraints(1:2:2 * numPts, :) = [-points1(:, 2), points1(:, 1), ...
                                          zeros(numPts, 1), -ones(numPts, 1), points2(:, 2)];
    constraints(2:2:2 * numPts, :) = [points1, ones(numPts, 1), ...
                                          zeros(numPts, 1), -points2(:, 1)];

    [~, ~, V] = svd(constraints, 0);
    h = V(:, end);
    T = eye(3, 'like', points);
    T(1:2, :) = [h(1:3)'; [-h(2), h(1), h(4)]] / h(5);
    T = denormalizeTform(T, normMatrix1, normMatrix2);
end

%--------------------------------------------------------------------------
% Rigid transformation matrix
function T = estimateRigid(points)
    %ESTIMATERIGID Estimate 2-D rigid transform (rotation + translation).
    %
    % Syntax
    %   T = estimateRigid(points)
    %
    % Inputs
    %   points - M-by-2-by-2 matched points array.
    %
    % Outputs
    %   T      - 3-by-3 rigid transform matrix.

    arguments
        points (:, 2, 2) double
    end

    points1 = points(:, :, 1);
    points2 = points(:, :, 2);

    % Find data centroid and deviations from centroid
    centroid1 = mean(points1);
    centroid2 = mean(points2);

    normPoints1 = points1 - centroid1;
    normPoints2 = points2 - centroid2;

    % Covariance matrix
    C = normPoints1' * normPoints2;

    [U, ~, V] = svd(C);

    % Handle the reflection case
    R = V * diag([ones(1, size(points1, 2) - 1) sign(det(U * V'))]) * U';

    % Compute the translation
    t = centroid2' - R * centroid1';
    T = eye(3, 'like', points);
    T(1:2, :) = [R, t];
end

%--------------------------------------------------------------------------
% Translation transformation matrix
function T = estimateTranslation(points)
    %ESTIMATETRANSLATION Estimate pure 2-D translation between matched points.
    %
    % Syntax
    %   T = estimateTranslation(points)
    %
    % Inputs
    %   points - M-by-2-by-2 matched points array.
    %
    % Outputs
    %   T      - 3-by-3 translation transform matrix.

    arguments
        points (:, 2, 2) double
    end

    points1 = points(:, :, 1);
    points2 = points(:, :, 2);
    T = eye(3, 'like', points);
    translation = mean(points2 - points1, 1);
    T(1:2, 3) = translation';
end

%--------------------------------------------------------------------------
% Evaluation functions
%--------------------------------------------------------------------------
function distance = evaluateTransform2d(tform, points)
    %EVALUATETRANSFORM2D Compute reprojection error for 2-D homogeneous transform.
    %
    % Syntax
    %   distance = evaluateTransform2d(tform, points)
    %
    % Inputs
    %   tform  - 3-by-3 homogeneous transform matrix.
    %   points - M-by-2-by-2 matched points array.
    %
    % Outputs
    %   distance - M-by-1 vector of Euclidean distances after transforming points1 to points2.

    arguments
        tform (3, 3) double
        points (:, 2, 2) double
    end

    points1 = points(:, :, 1);
    points2 = points(:, :, 2);
    numPoints = size(points1, 1);
    pt1h = [points1, ones(numPoints, 1, 'like', points)];
    pt1h = (tform * pt1h')';
    w = pt1h(:, 3);
    pt = pt1h(:, 1:2) ./ [w, w];
    delta = pt - points2;
    distance = hypot(delta(:, 1), delta(:, 2));
    distance(abs(pt1h(:, 3)) < eps(class(points))) = inf;
end

function distance = evaluateTranslation2d(tform, points)
    %EVALUATETRANSLATION2D Compute residuals for a pure translation model.
    %
    % Syntax
    %   distance = evaluateTranslation2d(tform, points)
    %
    % Inputs
    %   tform  - 3-by-3 translation transform matrix.
    %   points - M-by-2-by-2 matched points array.
    %
    % Outputs
    %   distance - M-by-1 vector of Euclidean distances after translation.

    arguments
        tform (3, 3) double
        points (:, 2, 2) double
    end

    points1 = points(:, :, 1);
    points2 = points(:, :, 2);

    tpoints1 = points1 + tform(1:2, 3)';
    distance = sqrt((tpoints1(:, 1) - points2(:, 1)) .^ 2 + ...
        (tpoints1(:, 2) - points2(:, 2)) .^ 2);
end

%--------------------------------------------------------------------------
% Normalization functions
%--------------------------------------------------------------------------
function [normalized, T] = normalizePoints(points)
    %NORMALIZEPOINTS Center points and scale them to a mean distance of sqrt(2).
    %
    % Syntax
    %   [normalized, T] = normalizePoints(points)
    %
    % Description
    %   Keeps the linear equations of the model fits well conditioned (Hartley
    %   and Zisserman).
    %
    % Inputs
    %   points - M-by-2 points [x y].
    %
    % Outputs
    %   normalized - M-by-2 normalized points.
    %   T          - 3-by-3 matrix from points to normalized points.

    arguments
        points (:, 2) double
    end

    centroid = mean(points', 2);
    centered = points' - centroid;
    meanDistance = mean(sqrt(sum(centered .^ 2)));

    scale = 1;
    if meanDistance > 0, scale = sqrt(2) / meanDistance; end % all points equal: no scaling

    normalized = (centered * scale)';
    T = [scale * eye(2), -scale * centroid; 0 0 1];
end

function tform = denormalizeTform(tform, normMatrix1, normMatrix2)
    %DENORMALIZETFORM Undo point normalization for a transform matrix.
    %
    % Syntax
    %   tform = denormalizeTform(tform, normMatrix1, normMatrix2)
    %
    % Inputs
    %   tform      - 3-by-3 transform estimated in the normalized space.
    %   normMatrix1- 3-by-3 normalization matrix for source points.
    %   normMatrix2- 3-by-3 normalization matrix for destination points.
    %
    % Outputs
    %   tform      - 3-by-3 transform in the original coordinate system.

    arguments
        tform (3, 3) double
        normMatrix1 (3, 3) double
        normMatrix2 (3, 3) double
    end

    tform = (normMatrix2 \ tform) * normMatrix1;
    tform = tform ./ tform(end);
end

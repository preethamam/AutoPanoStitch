function tests = testTransforms
    %TESTTRANSFORMS Tests of RANSAC and MLESAC.
    tests = functiontests(localfunctions);
end

function testKnownTransforms(testCase)
    % Both estimators recover the transform although 30% of the matches are wrong
    rng(2);
    a = deg2rad(10); R = [cos(a), -sin(a); sin(a), cos(a)]; t = [40; -25];
    models = {'translation', [eye(2), t; 0 0 1]; 'rigid', [R, t; 0 0 1]; 'similarity', [1.2 * R, t; 0 0 1]; ...
        'affine', [1.1 0.1 40; -0.05 0.9 -25; 0 0 1]; 'projective', [1.1 0.1 40; -0.05 0.9 -25; 1e-4 -5e-5 1]};
    first = 600 * rand(200, 2);
    corners = [1 600 600 1; 1 1 600 600; 1 1 1 1];
    options = struct('maxDistance', 2, 'confidence', 99.9, 'maxTrials', 2000);

    for k = 1:size(models, 1)
        truth = models{k, 2};
        p = truth * [first'; ones(1, 200)];
        second = (p(1:2, :) ./ p(3, :))' + 0.2 * randn(200, 2);
        second(1:60, :) = 600 * rand(60, 2);

        for estimate = {@estimateTransformationRANSAC, @estimateTransformationMLESAC}
            [H, inliers, isFound] = estimate{1}(first, second, models{k, 1}, options);
            verifyTrue(testCase, isFound);
            p = truth * corners; q = H * corners;
            verifyLessThan(testCase, max(abs(p(1:2, :) ./ p(3, :) - q(1:2, :) ./ q(3, :)), [], 'all'), 1, models{k, 1});
            verifyGreaterThan(testCase, nnz(inliers(61:end)), 130);
        end

    end

end

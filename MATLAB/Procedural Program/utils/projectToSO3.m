function R = projectToSO3(M)
    %PROJECTTOSO3 Nearest proper rotation of a 3-by-3 matrix.
    %
    % Syntax
    %   R = projectToSO3(M)
    %
    % Inputs
    %   M - 3-by-3 matrix.
    %
    % Outputs
    %   R - Closest rotation matrix, det(R) = +1.
    %
    % See also: svd, initializeCameraMatrices, bundleAdjustmentRKfFast

    arguments
        M (3, 3) double {mustBeFinite}
    end

    [U, ~, V] = svd(M);
    R = U * diag([1, 1, sign(det(U * V'))]) * V';
end

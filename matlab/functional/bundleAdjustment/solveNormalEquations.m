function [step, isSolved] = solveNormalEquations(A, damping, g)
    %SOLVENORMALEQUATIONS Step of the Levenberg-Marquardt method.
    %
    % Syntax
    %   [step, isSolved] = solveNormalEquations(A, damping, g)
    %
    % Description
    %   Solves (A + diag(damping)) * step = -g by Cholesky decomposition. For a sparse
    %   matrix, the images are first put into an order that keeps the factor sparse.
    %
    % Inputs
    %   A       - P-by-P symmetric matrix, full or sparse.
    %   damping - P-by-1 values that are added to the diagonal.
    %   g       - P-by-1 gradient.
    %
    % Outputs
    %   step     - P-by-1 change of the parameters; [] if it was not solved.
    %   isSolved - false if the damped matrix is not positive definite.
    %
    % See also: refineCameras, bundleAdjustmentHFast

    arguments
        A (:, :) double
        damping (:, 1) double
        g (:, 1) double
    end

    step = [];

    if issparse(A)
        P = numel(g);
        [R, flag, order] = chol(A + spdiags(damping, 0, P, P), 'vector');
        isSolved = flag == 0;
        if isSolved, step(order, 1) = -(R \ (R' \ g(order))); end
    else
        [R, flag] = chol(A + diag(damping));
        isSolved = flag == 0;
        if isSolved, step = -(R \ (R' \ g)); end
    end
end

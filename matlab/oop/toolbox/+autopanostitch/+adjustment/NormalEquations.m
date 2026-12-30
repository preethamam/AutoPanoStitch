classdef NormalEquations
    %NORMALEQUATIONS Linear equations of the bundle adjustment.
    %
    % Syntax
    %   [step, isSolved] = autopanostitch.adjustment.NormalEquations.solve(A, damping, g)
    %
    % Description
    %   Only linked images share entries, so the matrix of a large panorama consists
    %   almost only of zeros. From SparseFrom images on, it is stored and solved as a
    %   sparse matrix. A full matrix is faster for fewer images.
    %
    % See also: autopanostitch.adjustment.CameraOptimizer,
    %   autopanostitch.adjustment.HomographyOptimizer

    properties (Constant)
        % Number of images from which on the matrix is sparse
        SparseFrom = 1000
    end

    methods (Static)
        function [step, isSolved] = solve(A, damping, g)
            %SOLVE Step of the Levenberg-Marquardt method.
            %
            % Syntax
            %   [step, isSolved] = NormalEquations.solve(A, damping, g)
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
    end
end

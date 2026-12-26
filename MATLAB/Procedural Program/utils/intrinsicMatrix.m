function K = intrinsicMatrix(f, cx, cy)
    %INTRINSICMATRIX Camera matrix with square pixels.
    %
    % Syntax
    %   K = intrinsicMatrix(f, cx, cy)
    %
    % Inputs
    %   f      - Focal length in pixels. Not required to be finite, because the
    %            optimizer rejects bad trial steps itself.
    %   cx, cy - Principal point in pixels.
    %
    % Outputs
    %   K - 3-by-3 intrinsic matrix.
    %
    % See also: initializeCameraMatrices, bundleAdjustmentRKfFast

    arguments
        f (1, 1) double
        cx (1, 1) double
        cy (1, 1) double
    end

    K = [f, 0, cx; 0, f, cy; 0, 0, 1];
end

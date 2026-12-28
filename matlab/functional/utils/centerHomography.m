function Hc = centerHomography(H, sizeI, sizeJ)
    %CENTERHOMOGRAPHY Move the origin of a homography to the image centers.
    %
    % Syntax
    %   Hc = centerHomography(H, sizeI, sizeJ)
    %
    % Inputs
    %   H     - 3-by-3 homography that maps points of image j to image i.
    %   sizeI - Size of image i, [height width ...].
    %   sizeJ - Size of image j, [height width ...].
    %
    % Outputs
    %   Hc - 3-by-3 homography between coordinates relative to the image centers.
    %
    % See also: initializeCameraMatrices

    arguments
        H (3, 3) double
        sizeI (1, :) double {mustBePositive}
        sizeJ (1, :) double {mustBePositive}
    end

    toCenter = @(s) [1 0 s(2) / 2; 0 1 s(1) / 2; 0 0 1];
    Hc = toCenter(sizeI) \ H * toCenter(sizeJ);
end

function H = linkHomography(links, i, j)
    %LINKHOMOGRAPHY Homography between two linked images, in either direction.
    %
    % Syntax
    %   H = linkHomography(links, i, j)
    %
    % Inputs
    %   links - Struct array with the fields i, j (i < j) and H (image j to image i).
    %   i, j  - Image indices, in any order.
    %
    % Outputs
    %   H - 3-by-3 homography that maps image j to image i; [] if they are not linked.
    %
    % See also: imageMatching, initializeCameraMatrices, bundleAdjustmentRKfFast

    arguments
        links (1, :) struct
        i (1, 1) double {mustBeInteger, mustBePositive}
        j (1, 1) double {mustBeInteger, mustBePositive}
    end

    H = [];
    link = links([links.i] == min(i, j) & [links.j] == max(i, j));
    if ~isempty(link), H = link.H; end
    if i > j, H = inv(H); end
end

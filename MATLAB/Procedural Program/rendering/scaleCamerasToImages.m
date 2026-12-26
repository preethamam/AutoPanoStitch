function cameras = scaleCamerasToImages(cameras, reference, oldSizes, newSizes)
    %SCALECAMERASTOIMAGES Adapt cameras to images of another size.
    %
    % Syntax
    %   cameras = scaleCamerasToImages(cameras, reference, oldSizes, newSizes)
    %
    % Description
    %   Cameras estimated on resized images can render the original images after
    %   their intrinsics are scaled; rotations do not depend on the image size.
    %   Homographies of flat scenes are scaled on both sides, so that the canvas
    %   grows by the scale of the reference image.
    %
    % Inputs
    %   cameras   - 1-by-N camera struct array of one panorama with the fields K, f,
    %               cx, cy, isPlanar and, for flat scenes, H2refined.
    %   reference - Index of the reference camera.
    %   oldSizes  - N-by-3 sizes of the images used to estimate the cameras.
    %   newSizes  - N-by-3 sizes of the images to render.
    %
    % Outputs
    %   cameras - Cameras that match the new image sizes.
    %
    % See also: displayPanorama, renderPanorama

    arguments
        cameras (1, :) struct
        reference (1, 1) double {mustBeInteger, mustBePositive}
        oldSizes (:, 3) double {mustBePositive}
        newSizes (:, 3) double {mustBePositive}
    end

    % Pixel centers are at whole numbers: x_new = s * (x_old - 0.5) + 0.5
    s = newSizes(:, [2 1]) ./ oldSizes(:, [2 1]);
    scaling = @(k) [diag(s(k, :)), 0.5 * (1 - s(k, :)'); 0 0 1];

    for k = 1:numel(cameras)
        K = scaling(k) * cameras(k).K;
        cameras(k).K = K;
        cameras(k).f = K(1, 1);
        cameras(k).cx = K(1, 3);
        cameras(k).cy = K(2, 3);

        if cameras(k).isPlanar
            cameras(k).H2refined = scaling(reference) * cameras(k).H2refined / scaling(k);
        end

    end

end

classdef Camera
    %CAMERA Camera of one image: focal length, rotation and flat-scene homography.
    %
    % Syntax
    %   camera = autopanostitch.rendering.Camera(f, cx, cy)
    %   camera = autopanostitch.rendering.Camera(f, cx, cy, R)
    %
    % Description
    %   A world point X is seen at x = K * R * X, with x right, y down and z forward.
    %   Images of a flat scan have a homography to a common plane instead of a
    %   rotation.
    %
    % Inputs
    %   f      - Focal length in pixels.
    %   cx, cy - Principal point in pixels.
    %   R      - 3-by-3 rotation from the world to the camera (default eye(3)).
    %
    % See also: autopanostitch.adjustment.BundleAdjuster, autopanostitch.Panorama

    properties
        % 3-by-3 intrinsic matrix
        K (3, 3) double = eye(3)
        % 3-by-3 rotation from the world to the camera
        R (3, 3) double = eye(3)
        % true: image of a flat scan
        IsPlanar (1, 1) logical = false
        % Flat scans: homography from the image to the common plane
        PlaneHomography (:, :) double = []
        % Flat scans: "translation" | "planar" | "planarSkew" | "planarPerspective"
        FlatMotion (1, 1) string = ""
    end

    properties (Dependent)
        % Focal length in pixels
        F
        % Principal point in pixels
        Cx
        Cy
    end

    methods
        function obj = Camera(f, cx, cy, R)
            arguments
                f (1, 1) double = 1
                cx (1, 1) double = 0
                cy (1, 1) double = 0
                R (3, 3) double = eye(3)
            end

            obj.K = [f, 0, cx; 0, f, cy; 0, 0, 1];
            obj.R = R;
        end

        function f = get.F(obj)
            %F Focal length in pixels.
            %
            % Syntax
            %   f = camera.F
            %
            % Outputs
            %   f - Element (1, 1) of K.

            f = obj.K(1, 1);
        end

        function cx = get.Cx(obj)
            %CX Column of the principal point.
            %
            % Syntax
            %   cx = camera.Cx
            %
            % Outputs
            %   cx - Element (1, 3) of K, in pixels.

            cx = obj.K(1, 3);
        end

        function cy = get.Cy(obj)
            %CY Row of the principal point.
            %
            % Syntax
            %   cy = camera.Cy
            %
            % Outputs
            %   cy - Element (2, 3) of K, in pixels.

            cy = obj.K(2, 3);
        end

        function cameras = scaledTo(cameras, reference, oldSizes, newSizes)
            %SCALEDTO Adapt cameras to images of another size.
            %
            % Syntax
            %   cameras = cameras.scaledTo(reference, oldSizes, newSizes)
            %
            % Inputs
            %   cameras   - 1-by-N Camera array.
            %   reference - Reference image; sets the scale of the plane of flat scans.
            %   oldSizes  - N-by-3 image sizes that the cameras belong to.
            %   newSizes  - N-by-3 image sizes that they are needed for.
            %
            % Outputs
            %   cameras - Cameras for the new sizes.

            arguments
                cameras (1, :) autopanostitch.rendering.Camera
                reference (1, 1) double {mustBeInteger, mustBePositive}
                oldSizes (:, 3) double {mustBePositive}
                newSizes (:, 3) double {mustBePositive}
            end

            % Pixel centers are at whole numbers: x_new = s * (x_old - 0.5) + 0.5
            s = newSizes(:, [2 1]) ./ oldSizes(:, [2 1]);
            scaling = @(k) [diag(s(k, :)), 0.5 * (1 - s(k, :)'); 0 0 1];

            for k = 1:numel(cameras)
                cameras(k).K = scaling(k) * cameras(k).K;

                if cameras(k).IsPlanar
                    cameras(k).PlaneHomography = scaling(reference) * cameras(k).PlaneHomography / scaling(k);
                end
            end
        end
    end
end

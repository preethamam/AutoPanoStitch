classdef CameraRig
    %CAMERARIG Rotating cameras of a panorama and the directions they cover.
    %
    % Syntax
    %   rig = autopanostitch.rendering.CameraRig(cameras, imageSizes)
    %
    % Inputs
    %   cameras    - 1-by-N Camera array.
    %   imageSizes - N-by-3 sizes [height width channels].
    %
    % See also: autopanostitch.rendering.Camera, autopanostitch.projections.Projection

    properties (SetAccess = private)
        Cameras (1, :) autopanostitch.rendering.Camera
        ImageSizes (:, 3) double
    end

    methods
        function obj = CameraRig(cameras, imageSizes)
            arguments
                cameras (1, :) autopanostitch.rendering.Camera
                imageSizes (:, 3) double {mustBePositive}
            end

            obj.Cameras = cameras;
            obj.ImageSizes = imageSizes;
        end

        function rays = rays(obj, edgePoints)
            %RAYS Viewing directions through a grid of points in every image.
            %
            % Syntax
            %   rays = obj.rays()
            %   rays = obj.rays(edgePoints)
            %
            % Inputs
            %   edgePoints - Additional points on each image edge (default 0).
            %
            % Outputs
            %   rays - 3-by-P-by-N world directions, not normalized.

            arguments
                obj (1, 1)
                edgePoints (1, 1) double {mustBeInteger, mustBeNonnegative} = 0
            end

            rays = zeros(3, 48 * 32 + 4 * edgePoints, numel(obj.Cameras));

            for i = 1:numel(obj.Cameras)
                rays(:, :, i) = obj.imageRays(obj.Cameras(i), obj.ImageSizes(i, :), edgePoints);
            end
        end

        function [thetaMin, thetaMax, low, high] = angularBounds(obj, vertical)
            %ANGULARBOUNDS Azimuth and latitude range of all images.
            %
            % Syntax
            %   [thetaMin, thetaMax, low, high] = obj.angularBounds()
            %   [thetaMin, thetaMax, low, high] = obj.angularBounds('height')
            %
            % Inputs
            %   vertical - 'angle' (default): latitude | 'height': height on a cylinder of
            %              radius 1.
            %
            % Outputs
            %   thetaMin, thetaMax - Azimuth range in radians.
            %   low, high          - Latitude or height range.

            arguments
                obj (1, 1)
                vertical {mustBeMember(vertical, {'angle', 'height'})} = 'angle'
            end

            all = reshape(obj.rays(), 3, []);
            [thetaMin, thetaMax] = bounds(atan2(all(1, :), all(3, :)));
            radius = hypot(all(1, :), all(3, :));

            if strcmp(vertical, 'height')
                [low, high] = bounds(all(2, :) ./ radius);
            else
                [low, high] = bounds(atan2(all(2, :), radius));
            end
        end

        function obj = turnedBy(obj, view)
            %TURNEDBY Express the rotations in the coordinates of a view.
            %
            % Syntax
            %   obj = obj.turnedBy(view)
            %
            % Inputs
            %   view - 3-by-3 rotation from the world to the view.
            %
            % Outputs
            %   obj - Rig with the turned cameras.

            arguments
                obj (1, 1)
                view (3, 3) double
            end

            for i = 1:numel(obj.Cameras), obj.Cameras(i).R = obj.Cameras(i).R * view'; end
        end

        function obj = withSeamInGap(obj)
            %WITHSEAMINGAP Turn the world so that the cut at 180 degrees hits no image.
            %
            % Syntax
            %   obj = obj.withSeamInGap()
            %
            % Description
            %   The cut goes to the middle of the widest azimuth range without an image.
            %   Nothing changes if the cut is free already or if there is no gap.
            %
            % Outputs
            %   obj - Rig with the turned cameras, or the input if nothing changes.

            arguments
                obj (1, 1)
            end

            nBins = 3600; % 0.1 deg azimuth bins, bin 1 starts at -180 deg
            binW = 2 * pi / nBins;
            covered = false(1, nBins);

            for i = 1:numel(obj.Cameras)
                R = obj.Cameras(i).R;
                rays = obj.imageRays(obj.Cameras(i), obj.ImageSizes(i, :), 0);
                theta = atan2(rays(1, :), rays(3, :));

                % Azimuth interval of this image, measured from its optical axis
                thetaC = atan2(R(3, 1), R(3, 3));
                rel = mod(theta - thetaC + pi, 2 * pi) - pi;
                b = floor((thetaC + min(rel) + pi) / binW):floor((thetaC + max(rel) + pi) / binW);
                covered(mod(b, nBins) + 1) = true;
            end

            if all(covered) || ~any(covered) || ~(covered(1) && covered(end)), return, end

            % Widest circular run of uncovered bins (bin 1 is covered: no wrap-around)
            d = diff([false, ~covered, false]);
            runStart = find(d == 1); runEnd = find(d == -1) - 1;
            [~, k] = max(runEnd - runStart);
            gapCenter = (runStart(k) + runEnd(k) - 1) / 2 * binW + binW / 2 - pi;

            % New azimuth = old azimuth + a, with gapCenter + a = pi
            a = pi - gapCenter;
            obj = obj.turnedBy([cos(a), 0, sin(a); 0, 1, 0; -sin(a), 0, cos(a)]);
        end

        function view = viewToward(obj, pitch)
            %VIEWTOWARD View toward the middle of all images, without roll.
            %
            % Syntax
            %   view = obj.viewToward()
            %   view = obj.viewToward(pitch)
            %
            % Inputs
            %   pitch - Latitude of the view in radians, pi/2: down (default: the middle).
            %
            % Outputs
            %   view - 3-by-3 rotation from the world to the view.

            arguments
                obj (1, 1)
                pitch (1, 1) double = NaN
            end

            % Bounds must not wrap at +/-180 deg. The returned view is expressed in the
            % original world frame: undo the azimuth shift through the first camera.
            shifted = obj.withSeamInGap();
            [thetaMin, thetaMax, phiMin, phiMax] = shifted.angularBounds();
            t = (thetaMin + thetaMax) / 2; p = (phiMin + phiMax) / 2;
            if ~isnan(pitch), p = pitch; end

            view = [cos(t), 0, -sin(t); ...
                        -sin(p) * sin(t), cos(p), -sin(p) * cos(t); ...
                        cos(p) * sin(t), sin(p), cos(p) * cos(t)];
            view = view * shifted.Cameras(1).R' * obj.Cameras(1).R;
        end

        function span = span(obj)
            %SPAN Azimuth range of all images in radians, not cut at 180 degrees.
            %
            % Syntax
            %   span = obj.span()
            %
            % Outputs
            %   span - Angle, up to 2 * pi.

            arguments
                obj (1, 1)
            end

            [thetaMin, thetaMax] = obj.withSeamInGap().angularBounds();
            span = thetaMax - thetaMin;
        end

        function view = centeredView(obj, fallback)
            %CENTEREDVIEW View toward the middle, if the images cover less than 180 degrees.
            %
            % Syntax
            %   view = obj.centeredView(fallback)
            %
            % Inputs
            %   fallback - 3-by-3 rotation returned for wider panoramas.
            %
            % Outputs
            %   view - 3-by-3 rotation from the world to the view.

            arguments
                obj (1, 1)
                fallback (3, 3) double
            end

            view = fallback;
            if obj.span() < pi, view = obj.viewToward(); end
        end

        function tf = exceedsPlane(obj)
            %EXCEEDSPLANE True if the images don't fit on a plane.
            %
            % Syntax
            %   tf = obj.exceedsPlane()
            %
            % Outputs
            %   tf - true if they cover 180 degrees or more and parts of an image lie
            %        behind the plane.

            arguments
                obj (1, 1)
            end

            tf = false;
            if rad2deg(obj.span()) < 180, return, end
            meanAxis = zeros(3, 1);
            for camera = obj.Cameras, meanAxis = meanAxis + camera.R(3, :)'; end

            % An image is in front of the plane when all four corners are
            for i = 1:numel(obj.Cameras)
                H = obj.ImageSizes(i, 1); W = obj.ImageSizes(i, 2);
                corners = obj.Cameras(i).R' * (obj.Cameras(i).K \ [1 W W 1; 1 1 H H; 1 1 1 1]);
                tf = tf || any(meanAxis' * corners <= 0);
            end
        end
    end

    methods (Static)
        function rays = imageRays(camera, imageSize, edgePoints)
            %IMAGERAYS Viewing directions through a grid of points in one image.
            %
            % Syntax
            %   rays = CameraRig.imageRays(camera, imageSize, edgePoints)
            %
            % Inputs
            %   camera     - Camera object.
            %   imageSize  - [height width channels].
            %   edgePoints - Additional points on each image edge.
            %
            % Outputs
            %   rays - 3-by-P world directions, not normalized.

            arguments
                camera (1, 1) autopanostitch.rendering.Camera
                imageSize (1, 3) double
                edgePoints (1, 1) double
            end

            H = imageSize(1); W = imageSize(2);
            [u, v] = meshgrid(linspace(1, W, 48), linspace(1, H, 32));
            xe = linspace(1, W, edgePoints); ye = linspace(1, H, edgePoints);
            low = ones(1, edgePoints);
            u = [u(:)', xe, xe, low, W * low]; v = [v(:)', low, H * low, ye, ye];
            rays = camera.R' * (camera.K \ [u; v; ones(1, numel(u))]);
        end
    end
end

classdef Planar < autopanostitch.projections.PlaneProjection
    %PLANAR Straight lines stay straight; below 180 degrees.
    %
    % Syntax
    %   projection = autopanostitch.projections.Planar()
    %
    % Description
    %   a and b are the position on the plane z = 1, at the distance tan(c) from the
    %   center for the angle c to the view direction.
    %
    % See also: autopanostitch.projections.Projection

    methods
        function obj = Planar()
            obj.Name = "planar";
            obj.IsStretched = true;
        end

        function [a, b] = toSurface(~, rays)
            %TOSURFACE Surface position of viewing rays.
            %
            % Syntax
            %   [a, b] = obj.toSurface(rays)
            %
            % Inputs
            %   rays - 3-by-P viewing rays, not normalized.
            %
            % Outputs
            %   a, b - 1-by-P position on the plane z = 1; NaN behind it.

            arguments
                ~
                rays (3, :) {mustBeNumeric}
            end

            z = rays(3, :);
            z(z <= 0) = NaN; % behind the plane
            a = rays(1, :) ./ z; b = rays(2, :) ./ z;
        end

        function [sx, cx, cy, sy, cz, visible] = toRays(~, a, b, ~)
            %TORAYS Viewing rays of surface positions.
            %
            % Syntax
            %   [sx, cx, cy, sy, cz, visible] = obj.toRays(a, b, useGPU)
            %
            % Description
            %   The rays are [sx * cy, sy, cx * cy + cz].
            %
            % Inputs
            %   a, b   - Surface positions: a row and a column, or the other way around
            %            for transverse projections.
            %   useGPU - Not used here.
            %
            % Outputs
            %   sx, cx  - Factors that depend on a.
            %   cy, sy  - Factors that depend on b.
            %   cz      - Additional depth, here 0.
            %   visible - []: all rays are visible.

            arguments
                ~
                a {mustBeNumeric}
                b {mustBeNumeric}
                ~
            end

            sx = a; cx = ones(size(a)); cy = ones(size(b)); sy = b;
            cz = zeros(size(b)); visible = [];
        end
    end

    methods (Access = protected)
        function z = usableDepth(~, rays)
            %USABLEDEPTH Depth that x and y are divided by for the bounds.
            %
            % Syntax
            %   z = obj.usableDepth(rays)
            %
            % Inputs
            %   rays - 3-by-P rays in the coordinates of the view.
            %
            % Outputs
            %   z - 1-by-P depths, NaN behind the plane or grazing it.

            arguments
                ~
                rays (3, :) {mustBeNumeric}
            end

            z = rays(3, :);
            z(z <= 1e-4) = NaN; % behind the plane or grazing it
        end

        function view = chooseView(obj, rig, rays, reference, options)
            %CHOOSEVIEW View of the setting Panorama.PlanarView.
            %
            % Syntax
            %   view = obj.chooseView(rig, rays, reference, options)
            %
            % Inputs
            %   rig       - CameraRig object.
            %   rays      - 3-by-P-by-N world directions of the images.
            %   reference - Reference image.
            %   options   - RenderOptions object.
            %
            % Outputs
            %   view - 3-by-3 rotation from the world to the view.

            arguments
                obj (1, 1)
                rig (1, 1) autopanostitch.rendering.CameraRig
                rays (3, :, :) double
                reference (1, 1) double
                options (1, 1) autopanostitch.rendering.RenderOptions
            end

            view = rig.Cameras(reference).R;
            kind = options.Panorama.PlanarView;

            if kind == "center" && rad2deg(rig.span()) < 180
                view = rig.centeredView(view); % the middle, not along an existing camera
            elseif kind ~= "reference"
                view = obj.smallestView(rig, rays, options);
            end
        end

        function limits = adjustLimits(~, limits, rig, view, options)
            %ADJUSTLIMITS Limit the height, unless Panorama.PlanarFullHeight is set.
            %
            % Syntax
            %   limits = obj.adjustLimits(limits, rig, view, options)
            %
            % Inputs
            %   limits  - [aMin bMin; aMax bMax].
            %   rig     - CameraRig object.
            %   view    - 3-by-3 rotation from the world to the view.
            %   options - RenderOptions object.
            %
            % Outputs
            %   limits - Changed bounds.

            arguments
                ~
                limits (2, 2) double
                rig (1, 1) autopanostitch.rendering.CameraRig
                view (3, 3) double
                options (1, 1) autopanostitch.rendering.RenderOptions
            end

            if options.Panorama.PlanarFullHeight, return, end

            % v = h / cos(theta): the corners of a wide panorama flare out far
            % beyond the scene height h, so limit v to a multiple of h
            [~, ~, low, high] = rig.turnedBy(view).angularBounds('height');
            half = options.PlanarVertStretch * (high - low) / 2;
            limits(1, 2) = max(limits(1, 2), (low + high) / 2 - half);
            limits(2, 2) = min(limits(2, 2), (low + high) / 2 + half);
        end
    end
end

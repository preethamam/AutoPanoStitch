classdef Stereographic < autopanostitch.projections.PlaneProjection
    %STEREOGRAPHIC Round pictures below 360 degrees, seen from an input image.
    %
    % Syntax
    %   projection = autopanostitch.projections.Stereographic()
    %
    % Description
    %   a and b are the position on a plane seen from the opposite pole, at the
    %   distance tan(c/2) from the center for the angle c to the view direction.
    %
    % See also: autopanostitch.projections.StereographicDown

    methods
        function obj = Stereographic()
            obj.Name = "stereographic";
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
            %   a, b - 1-by-P position on the plane seen from the opposite pole; NaN at
            %          that pole.

            arguments
                ~
                rays (3, :) {mustBeNumeric}
            end

            z = rays(3, :) + sqrt(sum(rays .^ 2, 1));
            z(z <= 0) = NaN; % the opposite pole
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
            %   cz      - Additional depth, depends on b.
            %   visible - []: all rays are visible.

            arguments
                ~
                a {mustBeNumeric}
                b {mustBeNumeric}
                ~
            end

            sx = 2 * a; cx = 1 - a .^ 2; cy = ones(size(b)); sy = 2 * b;
            cz = -b .^ 2; visible = [];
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
            %   z - 1-by-P depths seen from the opposite pole, NaN at that pole.

            arguments
                ~
                rays (3, :) {mustBeNumeric}
            end

            z = rays(3, :) + sqrt(sum(rays .^ 2, 1)); % seen from the opposite pole
            z(z <= 1e-6 * (z - rays(3, :))) = NaN;
        end

        function view = chooseView(obj, rig, rays, ~, options)
            %CHOOSEVIEW View of the image with the smallest canvas.
            %
            % Syntax
            %   view = obj.chooseView(rig, rays, reference, options)
            %
            % Inputs
            %   rig       - CameraRig object.
            %   rays      - 3-by-P-by-N world directions of the images.
            %   reference - Reference image; not used here.
            %   options   - RenderOptions object.
            %
            % Outputs
            %   view - 3-by-3 rotation from the world to the view.

            arguments
                obj (1, 1)
                rig (1, 1) autopanostitch.rendering.CameraRig
                rays (3, :, :) double
                ~
                options (1, 1) autopanostitch.rendering.RenderOptions
            end

            view = obj.smallestView(rig, rays, options);
        end

        function limits = viewLimits(obj, rays, view, options)
            %VIEWLIMITS Centered, square bounds (like PTGui).
            %
            % Syntax
            %   limits = obj.viewLimits(rays, view, options)
            %
            % Inputs
            %   rays    - 3-by-P-by-N world directions of the images.
            %   view    - 3-by-3 rotation from the world to the view.
            %   options - RenderOptions object.
            %
            % Outputs
            %   limits - [aMin bMin; aMax bMax].

            arguments
                obj (1, 1)
                rays (3, :, :) double
                view (3, 3) double
                options (1, 1) autopanostitch.rendering.RenderOptions
            end

            limits = viewLimits@autopanostitch.projections.PlaneProjection(obj, rays, view, options);
            limits = max(abs(limits(:))) * [-1, -1; 1, 1];
        end
    end
end

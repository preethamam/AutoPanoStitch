classdef (Abstract) DiskProjection < autopanostitch.projections.Projection
    %DISKPROJECTION Round pictures with a circular edge.
    %
    % Description
    %   Subclasses give the distance from the center for the angle c to the view
    %   direction, and the largest distance Radius.
    %
    % See also: autopanostitch.projections.Fisheye, autopanostitch.projections.Orthographic

    properties (SetAccess = protected)
        % Distance from the center that shows everything the projection can show
        Radius (1, 1) double {mustBePositive} = 1
    end

    methods (Abstract, Access = protected)
        % Distance from the center of the picture.
        %
        % Inputs
        %   off - Parts of the rays across the view direction
        %   z   - Parts of the rays along the view direction
        %
        % Outputs
        %   distance - Distances, NaN for hidden rays
        distance = radialDistance(obj, off, z)

        % Depth of the rays at a distance from the center.
        %
        % Inputs
        %   distance - Distances from the center of the picture
        %
        % Outputs
        %   cz      - Depth of the rays along the view direction
        %   visible - Single mask, 1 inside the circle
        [cz, visible] = radialDepth(obj, distance)
    end

    methods
        function [a, b] = toSurface(obj, rays)
            %TOSURFACE Surface position of viewing rays.
            %
            % Syntax
            %   [a, b] = obj.toSurface(rays)
            %
            % Inputs
            %   rays - 3-by-P viewing rays, not normalized.
            %
            % Outputs
            %   a, b - 1-by-P position in the picture, relative to its center; NaN for
            %          hidden rays.

            arguments
                obj (1, 1)
                rays (3, :) {mustBeNumeric}
            end

            off = hypot(rays(1, :), rays(2, :));
            scale = obj.radialDistance(off, rays(3, :)) ./ max(off, realmin);
            a = rays(1, :) .* scale; b = rays(2, :) .* scale;
        end

        function [sx, cx, cy, sy, cz, visible] = toRays(obj, a, b, useGPU)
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
            %   useGPU - true: compute the depth on the current GPU.
            %
            % Outputs
            %   sx, cx  - Factors that depend on a.
            %   cy, sy  - Factors that depend on b.
            %   cz      - Depth of the rays, a full matrix.
            %   visible - Single mask, 1 where the surface shows a ray.

            arguments
                obj (1, 1)
                a {mustBeNumeric}
                b {mustBeNumeric}
                useGPU (1, 1) logical
            end

            % Outside the circle the ray stays at its edge, so that the colors
            % continue smoothly for the blending
            sx = a; cx = zeros(size(a)); cy = ones(size(b)); sy = b;
            if useGPU, a = gpuArray(a); b = gpuArray(b); end
            [cz, visible] = obj.radialDepth(hypot(a, b));
        end
    end

    methods (Access = protected)
        function layout = arrange(obj, rig, ~, options)
            %ARRANGE View toward the middle of the images, and the limits.
            %
            % Syntax
            %   layout = obj.arrange(rig, reference, options)
            %
            % Inputs
            %   rig       - CameraRig object.
            %   reference - Reference image; not used here.
            %   options   - RenderOptions object.
            %
            % Outputs
            %   layout - Struct, see emptyLayout.

            arguments
                obj (1, 1)
                rig (1, 1) autopanostitch.rendering.CameraRig
                ~
                options (1, 1) autopanostitch.rendering.RenderOptions
            end

            layout = obj.emptyLayout(rig);
            layout.View = rig.viewToward();
            limits = obj.surfaceLimits(rig.rays(512), layout.View, obj.Radius * [1 1], ...
                'more than 90 deg from the center');
            pad = options.Margin * (limits(2, :) - limits(1, :));
            layout.Limits = max(min(limits + [-pad; pad], obj.Radius), -obj.Radius);
        end
    end
end

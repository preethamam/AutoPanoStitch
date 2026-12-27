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
        % Distance from the center for the parts across and along the view direction
        distance = radialDistance(obj, off, z)

        % Depth of the rays at a distance, and a mask of the visible ones
        [cz, visible] = radialDepth(obj, distance)
    end

    methods
        function [a, b] = toSurface(obj, rays)
            %TOSURFACE Surface position of viewing rays, see Projection.

            off = hypot(rays(1, :), rays(2, :));
            scale = obj.radialDistance(off, rays(3, :)) ./ max(off, realmin);
            a = rays(1, :) .* scale; b = rays(2, :) .* scale;
        end

        function [sx, cx, cy, sy, cz, visible] = toRays(obj, a, b, useGPU)
            %TORAYS Viewing rays of surface positions, see Projection.

            % Outside the circle the ray stays at its edge, so that the colors
            % continue smoothly for the blending
            sx = a; cx = zeros(size(a)); cy = ones(size(b)); sy = b;
            if useGPU, a = gpuArray(a); b = gpuArray(b); end
            [cz, visible] = obj.radialDepth(hypot(a, b));
        end
    end

    methods (Access = protected)
        function layout = arrange(obj, rig, ~, options)
            %ARRANGE View and limits, see Projection.

            layout = obj.emptyLayout(rig);
            layout.View = rig.viewToward();
            limits = obj.surfaceLimits(rig.rays(512), layout.View, obj.Radius * [1 1], ...
                'more than 90 deg from the center');
            pad = options.Margin * (limits(2, :) - limits(1, :));
            layout.Limits = max(min(limits + [-pad; pad], obj.Radius), -obj.Radius);
        end
    end
end

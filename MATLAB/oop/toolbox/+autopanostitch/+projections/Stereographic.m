classdef Stereographic < autopanostitch.projections.PlaneProjection
    %STEREOGRAPHIC Round pictures below 360 degrees, seen from an input image.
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
            %TOSURFACE Surface position of viewing rays, see Projection.

            z = rays(3, :) + sqrt(sum(rays .^ 2, 1));
            z(z <= 0) = NaN; % the opposite pole
            a = rays(1, :) ./ z; b = rays(2, :) ./ z;
        end

        function [sx, cx, cy, sy, cz, visible] = toRays(~, a, b, ~)
            %TORAYS Viewing rays of surface positions, see Projection.

            sx = 2 * a; cx = 1 - a .^ 2; cy = ones(size(b)); sy = 2 * b;
            cz = -b .^ 2; visible = [];
        end
    end

    methods (Access = protected)
        function z = usableDepth(~, rays)
            %USABLEDEPTH Depth for the bounds, see PlaneProjection.

            z = rays(3, :) + sqrt(sum(rays .^ 2, 1)); % seen from the opposite pole
            z(z <= 1e-6 * (z - rays(3, :))) = NaN;
        end

        function view = chooseView(obj, rig, rays, ~, options)
            %CHOOSEVIEW Image with the smallest canvas, see PlaneProjection.

            view = obj.smallestView(rig, rays, options);
        end

        function limits = viewLimits(obj, rays, view, options)
            %VIEWLIMITS Centered, square bounds (like PTGui), see PlaneProjection.

            limits = viewLimits@autopanostitch.projections.PlaneProjection(obj, rays, view, options);
            limits = max(abs(limits(:))) * [-1, -1; 1, 1];
        end
    end
end

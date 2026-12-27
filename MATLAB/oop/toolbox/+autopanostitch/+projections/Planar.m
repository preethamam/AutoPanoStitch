classdef Planar < autopanostitch.projections.PlaneProjection
    %PLANAR Straight lines stay straight; below 180 degrees.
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
            %TOSURFACE Surface position of viewing rays, see Projection.

            z = rays(3, :);
            z(z <= 0) = NaN; % behind the plane
            a = rays(1, :) ./ z; b = rays(2, :) ./ z;
        end

        function [sx, cx, cy, sy, cz, visible] = toRays(~, a, b, ~)
            %TORAYS Viewing rays of surface positions, see Projection.

            sx = a; cx = ones(size(a)); cy = ones(size(b)); sy = b;
            cz = zeros(size(b)); visible = [];
        end
    end

    methods (Access = protected)
        function z = usableDepth(~, rays)
            %USABLEDEPTH Depth for the bounds, see PlaneProjection.

            z = rays(3, :);
            z(z <= 1e-4) = NaN; % behind the plane or grazing it
        end

        function view = chooseView(obj, rig, rays, reference, options)
            %CHOOSEVIEW View of the setting Panorama.PlanarView, see PlaneProjection.

            view = rig.Cameras(reference).R;
            kind = options.Panorama.PlanarView;

            if kind == "center" && rad2deg(rig.span()) < 180
                view = rig.centeredView(view); % the middle, not along an existing camera
            elseif kind ~= "reference"
                view = obj.smallestView(rig, rays, options);
            end
        end

        function limits = adjustLimits(~, limits, rig, view, options)
            %ADJUSTLIMITS Limit the height if it is asked for, see PlaneProjection.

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

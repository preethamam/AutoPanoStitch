classdef Vedutismo < autopanostitch.projections.Projection
    %VEDUTISMO Streets and interiors up to 240 degrees; vertical lines stay straight.
    %
    % Syntax
    %   projection = autopanostitch.projections.Vedutismo(isTransverse)
    %
    % Description
    %   Also called Panini: a cylinder seen from the opposite side of its wall.
    %   a = 2*tan(t/2) and b = 2*tan(p)/(1 + cos(t)) for the azimuth t and latitude p.
    %
    % Inputs
    %   isTransverse - true: horizontal lines stay straight (default false).
    %
    % See also: autopanostitch.projections.Projection

    methods
        function obj = Vedutismo(isTransverse)
            arguments
                isTransverse (1, 1) logical = false
            end

            obj.Name = "vedutismo";
            if isTransverse, obj.Name = "transverseVedutismo"; end
            obj.IsTransposed = isTransverse;
            obj.IsStretched = true;
        end

        function [a, b] = toSurface(~, rays)
            %TOSURFACE Surface position of viewing rays, see Projection.

            level = hypot(rays(1, :), rays(3, :)); % length in the horizontal plane
            depth = (level + rays(3, :)) / 2;
            depth(depth <= 1e-3 * level) = NaN; % straight behind the viewer
            a = rays(1, :) ./ depth; b = rays(2, :) ./ depth;
        end

        function [sx, cx, cy, sy, cz, visible] = toRays(~, a, b, ~)
            %TORAYS Viewing rays of surface positions, see Projection.

            sx = a; cx = 1 - a .^ 2 / 4; cy = ones(size(b)); sy = b;
            cz = zeros(size(b)); visible = [];
        end
    end

    methods (Access = protected)
        function layout = arrange(obj, rig, ~, options)
            %ARRANGE View and limits, see Projection.

            layout = obj.emptyLayout(rig);

            if obj.IsTransposed
                % The axis of the cylinder is horizontal: swap right and down
                layout.View = [0 1 0; 1 0 0; 0 0 1] * rig.viewToward();
            else
                layout.View = rig.viewToward(0); % level: vertical lines stay vertical
            end

            limits = obj.surfaceLimits(rig.rays(512), layout.View, [2 * tand(120 / 2), 4], ...
                'more than 120 deg from the center, or too close to the axis');
            pad = options.Margin * (limits(2, :) - limits(1, :));
            layout.Limits = limits + [-pad; pad];
        end
    end
end

classdef Cylindrical < autopanostitch.projections.TurnProjection
    %CYLINDRICAL Wide panoramas, up to 360 degrees.
    %
    % Syntax
    %   projection = autopanostitch.projections.Cylindrical(isTransverse)
    %
    % Description
    %   a: azimuth t, b: height tan(p) for the latitude p.
    %
    % Inputs
    %   isTransverse - true: the axis of the surface is horizontal (default false).
    %
    % See also: autopanostitch.projections.Projection

    methods
        function obj = Cylindrical(isTransverse)
            arguments
                isTransverse (1, 1) logical = false
            end

            obj = obj.named("Cylindrical", isTransverse);
        end

        function [a, b] = toSurface(~, rays)
            %TOSURFACE Surface position of viewing rays, see Projection.

            a = atan2(rays(1, :), rays(3, :));
            b = rays(2, :) ./ hypot(rays(1, :), rays(3, :));
        end

        function [sx, cx, cy, sy, cz, visible] = toRays(~, a, b, ~)
            %TORAYS Viewing rays of surface positions, see Projection.

            sx = sin(a); cx = cos(a); cy = ones(size(b)); sy = b;
            cz = zeros(size(b)); visible = [];
        end
    end

    methods (Access = protected)
        function [thetaMin, thetaMax, low, high] = turnBounds(obj, rig)
            %TURNBOUNDS Range of the images, see TurnProjection.

            [thetaMin, thetaMax, low, high] = rig.angularBounds('height');
            if obj.IsTransposed, [low, high] = obj.limitRange(low, high, tand(80), 80); end
        end
    end
end

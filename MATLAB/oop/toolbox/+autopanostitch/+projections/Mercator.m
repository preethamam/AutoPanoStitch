classdef Mercator < autopanostitch.projections.TurnProjection
    %MERCATOR Wide and tall panoramas, up to 85 degrees above and below the horizon.
    %
    % Syntax
    %   projection = autopanostitch.projections.Mercator(isTransverse)
    %
    % Description
    %   a: azimuth, b: stretched latitude asinh(tan(p)).
    %
    % Inputs
    %   isTransverse - true: the axis of the surface is horizontal (default false).
    %
    % See also: autopanostitch.projections.Projection

    methods
        function obj = Mercator(isTransverse)
            arguments
                isTransverse (1, 1) logical = false
            end

            obj = obj.named("Mercator", isTransverse);
        end

        function [a, b] = toSurface(~, rays)
            %TOSURFACE Surface position of viewing rays, see Projection.

            a = atan2(rays(1, :), rays(3, :));
            b = asinh(rays(2, :) ./ hypot(rays(1, :), rays(3, :)));
        end

        function [sx, cx, cy, sy, cz, visible] = toRays(~, a, b, ~)
            %TORAYS Viewing rays of surface positions, see Projection.

            sx = sin(a); cx = cos(a); cy = sech(b); sy = tanh(b);
            cz = zeros(size(b)); visible = [];
        end
    end

    methods (Access = protected)
        function [thetaMin, thetaMax, low, high] = turnBounds(obj, rig)
            %TURNBOUNDS Range of the images, see TurnProjection.

            [thetaMin, thetaMax, low, high] = rig.angularBounds();
            [low, high] = obj.limitRange(asinh(tan(low)), asinh(tan(high)), asinh(tand(85)), 85);
        end
    end
end

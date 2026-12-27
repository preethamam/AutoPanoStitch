classdef Spherical < autopanostitch.projections.TurnProjection
    %SPHERICAL Wide and tall panoramas, up to 360 x 180 degrees.
    %
    % Syntax
    %   projection = autopanostitch.projections.Spherical(isTransverse)
    %
    % Description
    %   a: azimuth, b: latitude.
    %
    % Inputs
    %   isTransverse - true: the axis of the surface is horizontal (default false).
    %
    % See also: autopanostitch.projections.Projection

    methods
        function obj = Spherical(isTransverse)
            arguments
                isTransverse (1, 1) logical = false
            end

            obj = obj.named("Spherical", isTransverse);
        end

        function [a, b] = toSurface(~, rays)
            %TOSURFACE Surface position of viewing rays, see Projection.

            a = atan2(rays(1, :), rays(3, :));
            b = atan2(rays(2, :), hypot(rays(1, :), rays(3, :)));
        end

        function [sx, cx, cy, sy, cz, visible] = toRays(~, a, b, ~)
            %TORAYS Viewing rays of surface positions, see Projection.

            sx = sin(a); cx = cos(a); cy = cos(b); sy = sin(b);
            cz = zeros(size(b)); visible = [];
        end
    end

    methods (Access = protected)
        function [thetaMin, thetaMax, low, high] = turnBounds(~, rig)
            %TURNBOUNDS Range of the images, see TurnProjection.

            [thetaMin, thetaMax, low, high] = rig.angularBounds();
        end
    end
end

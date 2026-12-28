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
            %TOSURFACE Surface position of viewing rays.
            %
            % Syntax
            %   [a, b] = obj.toSurface(rays)
            %
            % Inputs
            %   rays - 3-by-P viewing rays, not normalized.
            %
            % Outputs
            %   a, b - 1-by-P azimuth and latitude in radians.

            arguments
                ~
                rays (3, :) {mustBeNumeric}
            end

            a = atan2(rays(1, :), rays(3, :));
            b = atan2(rays(2, :), hypot(rays(1, :), rays(3, :)));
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

            sx = sin(a); cx = cos(a); cy = cos(b); sy = sin(b);
            cz = zeros(size(b)); visible = [];
        end
    end

    methods (Access = protected)
        function [thetaMin, thetaMax, low, high] = turnBounds(~, rig)
            %TURNBOUNDS Range of the images on the surface.
            %
            % Syntax
            %   [thetaMin, thetaMax, low, high] = obj.turnBounds(rig)
            %
            % Inputs
            %   rig - CameraRig object.
            %
            % Outputs
            %   thetaMin, thetaMax - Azimuth range in radians.
            %   low, high          - Latitude range in radians.

            arguments
                ~
                rig (1, 1) autopanostitch.rendering.CameraRig
            end

            [thetaMin, thetaMax, low, high] = rig.angularBounds();
        end
    end
end

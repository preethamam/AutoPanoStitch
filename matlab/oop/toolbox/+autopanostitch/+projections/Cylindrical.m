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
            %TOSURFACE Surface position of viewing rays.
            %
            % Syntax
            %   [a, b] = obj.toSurface(rays)
            %
            % Inputs
            %   rays - 3-by-P viewing rays, not normalized.
            %
            % Outputs
            %   a, b - 1-by-P azimuth in radians and height on the cylinder.

            arguments
                ~
                rays (3, :) {mustBeNumeric}
            end

            a = atan2(rays(1, :), rays(3, :));
            b = rays(2, :) ./ hypot(rays(1, :), rays(3, :));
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

            sx = sin(a); cx = cos(a); cy = ones(size(b)); sy = b;
            cz = zeros(size(b)); visible = [];
        end
    end

    methods (Access = protected)
        function [thetaMin, thetaMax, low, high] = turnBounds(obj, rig)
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
            %   low, high          - Height range on the cylinder; transverse: at most 80
            %                        degrees of latitude.

            arguments
                obj (1, 1)
                rig (1, 1) autopanostitch.rendering.CameraRig
            end

            [thetaMin, thetaMax, low, high] = rig.angularBounds('height');
            if obj.IsTransposed, [low, high] = obj.limitRange(low, high, tand(80), 80); end
        end
    end
end

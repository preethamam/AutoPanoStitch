classdef Orthographic < autopanostitch.projections.DiskProjection
    %ORTHOGRAPHIC Globe that shows up to 180 degrees.
    %
    % Syntax
    %   projection = autopanostitch.projections.Orthographic()
    %
    % Description
    %   The distance from the center is sin(c) for the angle c to the view direction.
    %
    % See also: autopanostitch.projections.Projection

    methods
        function obj = Orthographic()
            obj.Name = "orthographic";
        end
    end

    methods (Access = protected)
        function distance = radialDistance(~, off, z)
            %RADIALDISTANCE Distance from the center of the picture.
            %
            % Syntax
            %   distance = obj.radialDistance(off, z)
            %
            % Inputs
            %   off - Parts of the rays across the view direction.
            %   z   - Parts of the rays along the view direction.
            %
            % Outputs
            %   distance - Sine of the angle to the view direction; NaN on the far side of
            %              the globe.

            arguments
                ~
                off {mustBeNumeric}
                z {mustBeNumeric}
            end

            distance = off ./ hypot(off, z);
            distance(z < 0) = NaN; % far side of the globe
        end

        function [cz, visible] = radialDepth(~, distance)
            %RADIALDEPTH Depth of the rays at a distance from the center.
            %
            % Syntax
            %   [cz, visible] = obj.radialDepth(distance)
            %
            % Inputs
            %   distance - Distances from the center of the picture.
            %
            % Outputs
            %   cz      - Depth of the rays along the view direction.
            %   visible - Single mask, 1 inside the circle.

            arguments
                ~
                distance {mustBeNumeric}
            end

            cz = sqrt(max(1 - distance .^ 2, 0));
            visible = single(distance <= 1);
        end
    end
end

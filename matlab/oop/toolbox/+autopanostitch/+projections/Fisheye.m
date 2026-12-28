classdef Fisheye < autopanostitch.projections.DiskProjection
    %FISHEYE Round pictures up to 360 degrees.
    %
    % Syntax
    %   projection = autopanostitch.projections.Fisheye()
    %
    % Description
    %   The distance from the center is the angle c to the view direction.
    %
    % See also: autopanostitch.projections.Projection

    methods
        function obj = Fisheye()
            obj.Name = "fisheye";
            obj.Radius = pi - 1e-3;
        end
    end

    methods (Access = protected)
        function distance = radialDistance(obj, off, z)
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
            %   distance - Angle to the view direction; NaN outside the circle.

            arguments
                obj (1, 1)
                off {mustBeNumeric}
                z {mustBeNumeric}
            end

            distance = atan2(off, z);
            distance(distance > obj.Radius) = NaN;
        end

        function [cz, visible] = radialDepth(obj, distance)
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
                obj (1, 1)
                distance {mustBeNumeric}
            end

            angle = max(min(distance, obj.Radius), 1e-9);
            cz = max(distance, 1e-9) .* cot(angle);
            visible = single(distance <= obj.Radius);
        end
    end
end

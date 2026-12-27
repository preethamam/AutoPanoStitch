classdef Fisheye < autopanostitch.projections.DiskProjection
    %FISHEYE Round pictures up to 360 degrees.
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
            %RADIALDISTANCE Distance from the center, see DiskProjection.

            distance = atan2(off, z);
            distance(distance > obj.Radius) = NaN;
        end

        function [cz, visible] = radialDepth(obj, distance)
            %RADIALDEPTH Depth of the rays, see DiskProjection.

            angle = max(min(distance, obj.Radius), 1e-9);
            cz = max(distance, 1e-9) .* cot(angle);
            visible = single(distance <= obj.Radius);
        end
    end
end

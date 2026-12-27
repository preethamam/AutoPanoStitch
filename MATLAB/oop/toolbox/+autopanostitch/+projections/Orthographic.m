classdef Orthographic < autopanostitch.projections.DiskProjection
    %ORTHOGRAPHIC Globe that shows up to 180 degrees.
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
            %RADIALDISTANCE Distance from the center, see DiskProjection.

            distance = off ./ hypot(off, z);
            distance(z < 0) = NaN; % far side of the globe
        end

        function [cz, visible] = radialDepth(~, distance)
            %RADIALDEPTH Depth of the rays, see DiskProjection.

            cz = sqrt(max(1 - distance .^ 2, 0));
            visible = single(distance <= 1);
        end
    end
end

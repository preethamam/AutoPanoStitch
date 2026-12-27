classdef StereographicDown < autopanostitch.projections.Stereographic
    %STEREOGRAPHICDOWN Stereographic picture looking straight down (little planet).
    %
    % See also: autopanostitch.projections.Stereographic

    methods
        function obj = StereographicDown()
            obj.Name = "stereographicDown";
        end
    end

    methods (Access = protected)
        function view = chooseView(~, rig, ~, ~, ~)
            %CHOOSEVIEW Straight down, see PlaneProjection.

            view = rig.viewToward(pi / 2);
        end
    end
end

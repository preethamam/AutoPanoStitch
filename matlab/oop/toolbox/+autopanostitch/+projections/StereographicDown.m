classdef StereographicDown < autopanostitch.projections.Stereographic
    %STEREOGRAPHICDOWN Stereographic picture looking straight down (little planet).
    %
    % Syntax
    %   projection = autopanostitch.projections.StereographicDown()
    %
    % See also: autopanostitch.projections.Stereographic

    methods
        function obj = StereographicDown()
            obj.Name = "stereographicDown";
        end
    end

    methods (Access = protected)
        function view = chooseView(~, rig, ~, ~, ~)
            %CHOOSEVIEW View straight down.
            %
            % Syntax
            %   view = obj.chooseView(rig, rays, reference, options)
            %
            % Inputs
            %   rig                      - CameraRig object.
            %   rays, reference, options - Not used here.
            %
            % Outputs
            %   view - 3-by-3 rotation from the world to the view.

            arguments
                ~
                rig (1, 1) autopanostitch.rendering.CameraRig
                ~
                ~
                ~
            end

            view = rig.viewToward(pi / 2);
        end
    end
end

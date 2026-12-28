classdef Panorama < autopanostitch.settings.SettingsGroup
    %PANORAMA Settings group: Camera motion, projection and size of the panorama.
    %
    % Settings
    %   CameraMotion     - How the camera moved; "auto" detects flat scans and chooses their motion (auto | rotating | planar | planarSkew | planarPerspective | translation)
    %   Projection       - Names of autopanostitch.projections.Projection.names, "auto" or "all"; several as a string array
    %   FullSize         - true: render the original images | false: the reduced ones
    %   Scale            - Panorama size in percent of the full size
    %   MaxWidth         - Largest panorama width in pixels
    %   MaxHeight        - Largest panorama height in pixels
    %   CanvasColor      - Color of the empty canvas (black | white)
    %   PlanarView       - View of the planar projection: middle | image with the smallest canvas | reference image (center | minCanvas | reference)
    %   PlanarFullHeight - Planar projection: false crops it to about 1.2 times the scene height
    %   PlanarWideAction - Planar projection of 180 degrees or more: draw it cylindrical | only warn (cylindrical | warn)
    %
    % See also: autopanostitch.Settings

    properties
        % How the camera moved; "auto" detects flat scans and chooses their motion (auto | rotating | planar | planarSkew | planarPerspective | translation)
        CameraMotion (1, 1) string = "auto"
        % Names of autopanostitch.projections.Projection.names, "auto" or "all"; several as a string array
        Projection (1, :) string = "auto"
        % true: render the original images | false: the reduced ones
        FullSize (1, 1) logical = false
        % Panorama size in percent of the full size
        Scale (1, 1) double {mustBePositive, mustBeLessThanOrEqual(Scale, 100)} = 100
        % Largest panorama width in pixels
        MaxWidth (1, 1) double {mustBePositive} = Inf
        % Largest panorama height in pixels
        MaxHeight (1, 1) double {mustBePositive} = Inf
        % Color of the empty canvas (black | white)
        CanvasColor (1, 1) string = "black"
        % View of the planar projection: middle | image with the smallest canvas | reference image (center | minCanvas | reference)
        PlanarView (1, 1) string = "center"
        % Planar projection: false crops it to about 1.2 times the scene height
        PlanarFullHeight (1, 1) logical = true
        % Planar projection of 180 degrees or more: draw it cylindrical | only warn (cylindrical | warn)
        PlanarWideAction (1, 1) string = "cylindrical"
    end

    methods
        function obj = set.CameraMotion(obj, value)
            %CAMERAMOTION Check the value and take over its usual spelling.
            %
            % Syntax
            %   settings.Panorama.CameraMotion = value
            %
            % Inputs
            %   value - "auto" | "rotating" | "planar" | "planarSkew" |
            %           "planarPerspective" | "translation". Upper and lower case don't
            %           matter.
            %
            % Outputs
            %   obj - Settings group with the new value.

            obj.CameraMotion = obj.choice(value, ["auto", "rotating", "planar", "planarSkew", "planarPerspective", "translation"], "Panorama.CameraMotion");
        end

        function obj = set.Projection(obj, value)
            %PROJECTION Check the value and take over its usual spelling.
            %
            % Syntax
            %   settings.Panorama.Projection = value
            %
            % Inputs
            %   value - One or several projection names, see Projection.names; also "auto"
            %           | "all". Upper and lower case don't matter.
            %
            % Outputs
            %   obj - Settings group with the new value.

            allowed = [autopanostitch.projections.Projection.names(), "auto", "all"];
            obj.Projection = arrayfun(@(name) obj.choice(name, allowed, "Panorama.Projection"), string(value));
        end

        function obj = set.CanvasColor(obj, value)
            %CANVASCOLOR Check the value and take over its usual spelling.
            %
            % Syntax
            %   settings.Panorama.CanvasColor = value
            %
            % Inputs
            %   value - "black" | "white". Upper and lower case don't matter.
            %
            % Outputs
            %   obj - Settings group with the new value.

            obj.CanvasColor = obj.choice(value, ["black", "white"], "Panorama.CanvasColor");
        end

        function obj = set.PlanarView(obj, value)
            %PLANARVIEW Check the value and take over its usual spelling.
            %
            % Syntax
            %   settings.Panorama.PlanarView = value
            %
            % Inputs
            %   value - "center" | "minCanvas" | "reference". Upper and lower case don't
            %           matter.
            %
            % Outputs
            %   obj - Settings group with the new value.

            obj.PlanarView = obj.choice(value, ["center", "minCanvas", "reference"], "Panorama.PlanarView");
        end

        function obj = set.PlanarWideAction(obj, value)
            %PLANARWIDEACTION Check the value and take over its usual spelling.
            %
            % Syntax
            %   settings.Panorama.PlanarWideAction = value
            %
            % Inputs
            %   value - "cylindrical" | "warn". Upper and lower case don't matter.
            %
            % Outputs
            %   obj - Settings group with the new value.

            obj.PlanarWideAction = obj.choice(value, ["cylindrical", "warn"], "Panorama.PlanarWideAction");
        end
    end
end

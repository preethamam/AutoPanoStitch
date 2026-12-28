classdef Panorama
    %PANORAMA Images that belong together, their cameras and the pictures.
    %
    % See also: autopanostitch.Stitcher, autopanostitch.rendering.Camera

    properties
        % Number of the connected component, used in the file names
        Number (1, 1) double = 0
        % 1-by-N indices of the images in the image set
        ImageIndices (1, :) double = zeros(1, 0)
        % 1-by-N cameras of these images
        Cameras (1, :) autopanostitch.rendering.Camera = autopanostitch.rendering.Camera.empty(1, 0)
        % Reference image, as an index into Cameras
        Reference (1, 1) double = 1
        % Struct with one field per projection, each with the fields panorama,
        % annotated and cropped; only filled if the caller asks for the pictures
        Pictures (1, 1) struct = struct()
    end

    properties (Dependent)
        % true: flat scan
        IsPlanar
    end

    methods
        function tf = get.IsPlanar(obj)
            %ISPLANAR True for a flat scan.
            %
            % Syntax
            %   tf = panorama.IsPlanar
            %
            % Outputs
            %   tf - true if the cameras have homographies to a common plane.

            tf = ~isempty(obj.Cameras) && obj.Cameras(1).IsPlanar;
        end

        function motion = usedCameraMotion(obj, requested)
            %USEDCAMERAMOTION Camera motion, with "auto" replaced by the detected one.
            %
            % Syntax
            %   motion = obj.usedCameraMotion(requested)
            %
            % Inputs
            %   requested - Value of the setting Panorama.CameraMotion.
            %
            % Outputs
            %   motion - "rotating" or the name of a flat motion.

            arguments
                obj (1, 1) autopanostitch.Panorama
                requested (1, 1) string
            end

            motion = requested;

            if strcmpi(motion, "auto")
                motion = "rotating";
                if obj.IsPlanar, motion = obj.Cameras(1).FlatMotion; end
            end
        end
    end
end

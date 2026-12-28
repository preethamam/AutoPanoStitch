classdef Output < autopanostitch.settings.SettingsGroup
    %OUTPUT Settings group: Saved and shown pictures.
    %
    % Settings
    %   Save          - Save the panoramas
    %   Show          - Show the panoramas in figures
    %   Format        - File format (jpg | png | tif)
    %   JpegQuality   - Quality of JPEG files
    %   ImageNumbers  - Draw the image numbers on the annotated copy
    %   ImageOutlines - Draw the image outlines on the annotated copy
    %   Crop          - Save a cropped copy as well
    %   BlackRange    - Cropping: largest value of a black canvas
    %   WhiteRange    - Cropping: smallest value of a white canvas
    %
    % See also: autopanostitch.Settings

    properties
        % Save the panoramas
        Save (1, 1) logical = true
        % Show the panoramas in figures
        Show (1, 1) logical = false
        % File format (jpg | png | tif)
        Format (1, 1) string = "jpg"
        % Quality of JPEG files
        JpegQuality (1, 1) double {mustBeInRange(JpegQuality, 0, 100)} = 95
        % Draw the image numbers on the annotated copy
        ImageNumbers (1, 1) logical = true
        % Draw the image outlines on the annotated copy
        ImageOutlines (1, 1) logical = true
        % Save a cropped copy as well
        Crop (1, 1) logical = false
        % Cropping: largest value of a black canvas
        BlackRange (1, 1) double {mustBeInRange(BlackRange, 0, 255)} = 0
        % Cropping: smallest value of a white canvas
        WhiteRange (1, 1) double {mustBeInRange(WhiteRange, 0, 255)} = 250
    end

    methods
        function obj = set.Format(obj, value)
            %FORMAT Check the value and take over its usual spelling.
            %
            % Syntax
            %   settings.Output.Format = value
            %
            % Inputs
            %   value - "jpg" | "png" | "tif". Upper and lower case don't matter.
            %
            % Outputs
            %   obj - Settings group with the new value.

            obj.Format = obj.choice(value, ["jpg", "png", "tif"], "Output.Format");
        end
    end
end

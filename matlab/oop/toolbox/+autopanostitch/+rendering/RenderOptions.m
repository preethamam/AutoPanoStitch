classdef RenderOptions
    %RENDEROPTIONS Options for rendering one panorama.
    %
    % Syntax
    %   options = autopanostitch.rendering.RenderOptions()
    %   options = autopanostitch.rendering.RenderOptions.fromSettings(settings, resolution)
    %
    % See also: autopanostitch.rendering.PanoramaRenderer

    properties
        % Pixels per radian or plane unit
        Resolution (1, 1) double {mustBePositive} = 1000
        % Settings groups that are used as they are
        Panorama (1, 1) autopanostitch.settings.Panorama = autopanostitch.settings.Panorama()
        Gains (1, 1) autopanostitch.settings.Gains = autopanostitch.settings.Gains()
        Blending (1, 1) autopanostitch.settings.Blending = autopanostitch.settings.Blending()
        % Largest canvas of the strongly stretched projections in megapixels
        MaxMegapixel (1, 1) double {mustBePositive} = 50
        % Margin around the images, as a fraction of the size
        Margin (1, 1) double {mustBeNonnegative} = 0.01
        % Extra border of the planar and stereographic projections in pixels
        PixelPad (1, 1) double {mustBeNonnegative} = 24
        % Planar height limit relative to the scene if Panorama.PlanarFullHeight is false
        PlanarVertStretch (1, 1) double {mustBePositive} = 1.2
        % Percentiles of the image points that set the bounds of flat projections
        RobustPct (1, 2) double = [1 99]
        % Largest coordinate of these bounds
        UvAbsCap (1, 1) double {mustBePositive} = 8
        % Exponent of the view-angle weight
        AnglePower (1, 1) double {mustBeNonnegative} = 2
        % Blending method "none": "last" | "first" | "maxangle" | "maxweight";
        % "": "last", and "maxweight" for flat scans
        OverlapPolicy (1, 1) string {mustBeMember(OverlapPolicy, ["", "last", "first", "maxangle", "maxweight"])} = ""
        % false: CPU only
        UseGPU (1, 1) logical = true
        % Largest number of GPUs for the blending
        MaxGPUs (1, 1) double {mustBePositive} = Inf
        % Tile side in pixels, []: from the free memory
        TileSize double {mustBeScalarOrEmpty, mustBePositive} = []
    end

    methods (Static)
        function obj = fromSettings(settings, resolution)
            %FROMSETTINGS Options from the settings of the program.
            %
            % Syntax
            %   obj = RenderOptions.fromSettings(settings, resolution)
            %
            % Inputs
            %   settings   - Settings object.
            %   resolution - Pixels per radian or plane unit.
            %
            % Outputs
            %   obj - RenderOptions object.

            arguments
                settings (1, 1) autopanostitch.Settings
                resolution (1, 1) double {mustBePositive}
            end

            obj = autopanostitch.rendering.RenderOptions();
            obj.Resolution = resolution;
            obj.Panorama = settings.Panorama;
            obj.Gains = settings.Gains;
            obj.Blending = settings.Blending;
            obj.MaxGPUs = settings.Parallel.MaxGPUs;
        end
    end
end

classdef Blending < autopanostitch.settings.SettingsGroup
    %BLENDING Settings group: Seams and blending.
    %
    % Settings
    %   Method     - How the images are blended (multiband | linear | none)
    %   SeamFinder - Multiband only: one image per pixel | weighted average (graphcut | none)
    %   SeamBands  - Graph cut only: number of bands
    %   SeamBase   - Graph cut only: coarsest band near the seams | over the whole overlap (seam | feather)
    %   Bands      - Without seams only: number of bands
    %   Sigma      - Without seams only: sigma of the Gaussian
    %
    % See also: autopanostitch.Settings

    properties
        % How the images are blended (multiband | linear | none)
        Method (1, 1) string = "multiband"
        % Multiband only: one image per pixel | weighted average (graphcut | none)
        SeamFinder (1, 1) string = "graphcut"
        % Graph cut only: number of bands
        SeamBands (1, 1) double {mustBeInteger, mustBePositive} = 7
        % Graph cut only: coarsest band near the seams | over the whole overlap (seam | feather)
        SeamBase (1, 1) string = "seam"
        % Without seams only: number of bands
        Bands (1, 1) double {mustBeInteger, mustBePositive} = 3
        % Without seams only: sigma of the Gaussian
        Sigma (1, 1) double {mustBeNonnegative} = 1
    end

    methods
        function obj = set.Method(obj, value)
            %METHOD Check the value and take over its usual spelling.
            %
            % Syntax
            %   settings.Blending.Method = value
            %
            % Inputs
            %   value - "multiband" | "linear" | "none". Upper and lower case don't
            %           matter.
            %
            % Outputs
            %   obj - Settings group with the new value.

            obj.Method = obj.choice(value, ["multiband", "linear", "none"], "Blending.Method");
        end

        function obj = set.SeamFinder(obj, value)
            %SEAMFINDER Check the value and take over its usual spelling.
            %
            % Syntax
            %   settings.Blending.SeamFinder = value
            %
            % Inputs
            %   value - "graphcut" | "none". Upper and lower case don't matter.
            %
            % Outputs
            %   obj - Settings group with the new value.

            obj.SeamFinder = obj.choice(value, ["graphcut", "none"], "Blending.SeamFinder");
        end

        function obj = set.SeamBase(obj, value)
            %SEAMBASE Check the value and take over its usual spelling.
            %
            % Syntax
            %   settings.Blending.SeamBase = value
            %
            % Inputs
            %   value - "seam" | "feather". Upper and lower case don't matter.
            %
            % Outputs
            %   obj - Settings group with the new value.

            obj.SeamBase = obj.choice(value, ["seam", "feather"], "Blending.SeamBase");
        end
    end
end

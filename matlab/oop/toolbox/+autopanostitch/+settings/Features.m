classdef Features < autopanostitch.settings.SettingsGroup
    %FEATURES Settings group: Feature detector and the settings of SIFT.
    %
    % Settings
    %   Detector          - Not binary: SIFT, vl_SIFT, SURF, KAZE | binary: HARRIS, FAST, BRISK, ORB (SIFT | vl_SIFT | HARRIS | FAST | SURF | BRISK | ORB | KAZE)
    %   Sigma             - SIFT only: sigma of the Gaussian
    %   LayersInOctave    - SIFT only: number of layers in each octave
    %   ContrastThreshold - SIFT only: removes weak features in regions of low contrast
    %   EdgeThreshold     - SIFT only: removes unstable features on edges
    %
    % See also: autopanostitch.Settings

    properties
        % Not binary: SIFT, vl_SIFT, SURF, KAZE | binary: HARRIS, FAST, BRISK, ORB (SIFT | vl_SIFT | HARRIS | FAST | SURF | BRISK | ORB | KAZE)
        Detector (1, 1) string = "SIFT"
        % SIFT only: sigma of the Gaussian
        Sigma (1, 1) double {mustBePositive} = 1.6
        % SIFT only: number of layers in each octave
        LayersInOctave (1, 1) double {mustBeInteger, mustBePositive} = 4
        % SIFT only: removes weak features in regions of low contrast
        ContrastThreshold (1, 1) double {mustBeInRange(ContrastThreshold, 0, 1)} = 0.00133
        % SIFT only: removes unstable features on edges
        EdgeThreshold (1, 1) double {mustBeGreaterThanOrEqual(EdgeThreshold, 1)} = 6
    end

    methods
        function obj = set.Detector(obj, value)
            %DETECTOR Check the value and take over its usual spelling.
            %
            % Syntax
            %   settings.Features.Detector = value
            %
            % Inputs
            %   value - "SIFT" | "vl_SIFT" | "HARRIS" | "FAST" | "SURF" | "BRISK" | "ORB"
            %           | "KAZE". Upper and lower case don't matter.
            %
            % Outputs
            %   obj - Settings group with the new value.

            obj.Detector = obj.choice(value, ["SIFT", "vl_SIFT", "HARRIS", "FAST", "SURF", "BRISK", "ORB", "KAZE"], "Features.Detector");
        end
    end
end

classdef Adjustment < autopanostitch.settings.SettingsGroup
    %ADJUSTMENT Settings group: Bundle adjustment.
    %
    % Settings
    %   MaxIterations - Largest number of Levenberg-Marquardt iterations
    %   Lambda        - First damping factor
    %   HuberSigma    - Limit of the Huber cost in pixels
    %   MaxMatches    - Largest number of matches per image pair, Inf: all
    %   OneDirection  - false: errors in both images | true: in one image
    %   FocalMethod   - Start value of the focal length (shumSzeliskiOneHPaper | wConstraint)
    %   Verbose       - Report every step of the adjustment
    %   VerboseInit   - Report the start values of the cameras
    %
    % See also: autopanostitch.Settings

    properties
        % Largest number of Levenberg-Marquardt iterations
        MaxIterations (1, 1) double {mustBeInteger, mustBePositive} = 100
        % First damping factor
        Lambda (1, 1) double {mustBePositive} = 1e-3
        % Limit of the Huber cost in pixels
        HuberSigma (1, 1) double {mustBePositive} = 2
        % Largest number of matches per image pair, Inf: all
        MaxMatches (1, 1) double {mustBePositive} = 500
        % false: errors in both images | true: in one image
        OneDirection (1, 1) logical = false
        % Start value of the focal length (shumSzeliskiOneHPaper | wConstraint)
        FocalMethod (1, 1) string = "shumSzeliskiOneHPaper"
        % Report every step of the adjustment
        Verbose (1, 1) logical = false
        % Report the start values of the cameras
        VerboseInit (1, 1) logical = false
    end

    methods
        function obj = set.FocalMethod(obj, value)
            %FOCALMETHOD Check the value and take over its usual spelling.
            %
            % Syntax
            %   settings.Adjustment.FocalMethod = value
            %
            % Inputs
            %   value - "shumSzeliskiOneHPaper" | "wConstraint". Upper and lower case
            %           don't matter.
            %
            % Outputs
            %   obj - Settings group with the new value.

            obj.FocalMethod = obj.choice(value, ["shumSzeliskiOneHPaper", "wConstraint"], "Adjustment.FocalMethod");
        end
    end
end

classdef Verification < autopanostitch.settings.SettingsGroup
    %VERIFICATION Settings group: Check of the image pairs with a homography.
    %
    % Settings
    %   UseMATLAB     - true: estgeotform2d of MATLAB | false: Method
    %   Method        - Own code: robust estimation (ransac | mlesac)
    %   MaxCandidates - Candidate pairs per image
    %   MaxTrials     - Largest number of trials
    %   MaxDistance   - Largest distance of an inlier in pixels
    %   Confidence    - Confidence to find the best model in percent
    %   Seed          - Seed of the random numbers; every image pair has its own stream
    %   ShowGraph     - Show the graph of the linked images
    %   ShowMatches   - Show the matches of all linked pairs, one after another
    %
    % See also: autopanostitch.Settings

    properties
        % true: estgeotform2d of MATLAB | false: Method
        UseMATLAB (1, 1) logical = false
        % Own code: robust estimation (ransac | mlesac)
        Method (1, 1) string = "ransac"
        % Candidate pairs per image
        MaxCandidates (1, 1) double {mustBeInteger, mustBePositive} = 6
        % Largest number of trials
        MaxTrials (1, 1) double {mustBeInteger, mustBePositive} = 1000
        % Largest distance of an inlier in pixels
        MaxDistance (1, 1) double {mustBePositive} = 3.5
        % Confidence to find the best model in percent
        Confidence (1, 1) double {mustBePositive, mustBeLessThan(Confidence, 100)} = 99.9
        % Seed of the random numbers; every image pair has its own stream
        Seed (1, 1) double {mustBeInteger, mustBeNonnegative} = 0
        % Show the graph of the linked images
        ShowGraph (1, 1) logical = false
        % Show the matches of all linked pairs, one after another
        ShowMatches (1, 1) logical = false
    end

    methods
        function obj = set.Method(obj, value)
            %METHOD Check the value and take over its usual spelling.
            %
            % Syntax
            %   settings.Verification.Method = value
            %
            % Inputs
            %   value - "ransac" | "mlesac". Upper and lower case don't matter.
            %
            % Outputs
            %   obj - Settings group with the new value.

            obj.Method = obj.choice(value, ["ransac", "mlesac"], "Verification.Method");
        end
    end
end

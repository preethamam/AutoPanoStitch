classdef Matching < autopanostitch.settings.SettingsGroup
    %MATCHING Settings group: Search for matching features.
    %
    % Settings
    %   Pairwise        - true: match pairs of images | false: globally, needs opencv_world4120.dll
    %   MaxRatio        - Ratio test, in the range (0, 1]
    %   UseMATLAB       - Pairwise only: true - matchFeatures of MATLAB | false - own code
    %   UseGPU          - Pairwise only: compare all features on the GPUs (exact); without a GPU, Method on the CPU
    %   Method          - Pairwise only: search on the CPU (Exhaustive | Approximate)
    %   NearestNeighbor - Own code only: approximate search (pca2nn | subsetpdist2 | kdtree)
    %   Threshold       - Pairwise only: largest distance of a match in percent; 10 or more for binary features
    %   K               - Global only: neighbors per feature
    %   BruteForce      - Global only: compare all binary features
    %
    % See also: autopanostitch.Settings

    properties
        % true: match pairs of images | false: globally, needs opencv_world4120.dll
        Pairwise (1, 1) logical = false
        % Ratio test, in the range (0, 1]
        MaxRatio (1, 1) double {mustBePositive, mustBeLessThanOrEqual(MaxRatio, 1)} = 0.6
        % Pairwise only: true - matchFeatures of MATLAB | false - own code
        UseMATLAB (1, 1) logical = true
        % Pairwise only: compare all features on the GPUs (exact); without a GPU, Method on the CPU
        UseGPU (1, 1) logical = true
        % Pairwise only: search on the CPU (Exhaustive | Approximate)
        Method (1, 1) string = "Approximate"
        % Own code only: approximate search (pca2nn | subsetpdist2 | kdtree)
        NearestNeighbor (1, 1) string = "subsetpdist2"
        % Pairwise only: largest distance of a match in percent; 10 or more for binary features
        Threshold (1, 1) double {mustBePositive, mustBeLessThanOrEqual(Threshold, 100)} = 1.5
        % Global only: neighbors per feature
        K (1, 1) double {mustBeInteger, mustBeGreaterThanOrEqual(K, 2)} = 10
        % Global only: compare all binary features
        BruteForce (1, 1) logical = false
    end

    methods
        function obj = set.Method(obj, value)
            %METHOD Check the value and take over its usual spelling.
            %
            % Syntax
            %   settings.Matching.Method = value
            %
            % Inputs
            %   value - "Exhaustive" | "Approximate". Upper and lower case don't matter.
            %
            % Outputs
            %   obj - Settings group with the new value.

            obj.Method = obj.choice(value, ["Exhaustive", "Approximate"], "Matching.Method");
        end

        function obj = set.NearestNeighbor(obj, value)
            %NEARESTNEIGHBOR Check the value and take over its usual spelling.
            %
            % Syntax
            %   settings.Matching.NearestNeighbor = value
            %
            % Inputs
            %   value - "pca2nn" | "subsetpdist2" | "kdtree". Upper and lower case don't
            %           matter.
            %
            % Outputs
            %   obj - Settings group with the new value.

            obj.NearestNeighbor = obj.choice(value, ["pca2nn", "subsetpdist2", "kdtree"], "Matching.NearestNeighbor");
        end
    end
end

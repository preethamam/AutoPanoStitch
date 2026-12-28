classdef Parallel < autopanostitch.settings.SettingsGroup
    %PARALLEL Settings group: Workers, GPUs and image sets at the same time.
    %
    % Settings
    %   NumWorkers - Number of parallel workers; limited to the size of the "Processes" profile
    %   PoolType   - Kind of parallel pool (the SIFT of MATLAB does not run on threads) (processes | threads)
    %   ImageSets  - Image sets stitched at the same time: "auto" - two per GPU if the RAM allows | N - up to N sets
    %   LargeSet   - Sets with more images are stitched alone, with all workers
    %   MaxGPUs    - Largest number of GPUs that work together, Inf: all. The result is the same
    %
    % See also: autopanostitch.Settings

    properties
        % Number of parallel workers; limited to the size of the "Processes" profile
        NumWorkers (1, 1) double {mustBeInteger, mustBePositive} = autopanostitch.settings.SettingsGroup.numProcessors()
        % Kind of parallel pool (the SIFT of MATLAB does not run on threads) (processes | threads)
        PoolType (1, 1) string = "processes"
        % Image sets stitched at the same time: "auto" - two per GPU if the RAM allows | N - up to N sets
        ImageSets {autopanostitch.settings.SettingsGroup.mustBeCountOrAuto} = "auto"
        % Sets with more images are stitched alone, with all workers
        LargeSet (1, 1) double {mustBeNonnegative} = 10
        % Largest number of GPUs that work together, Inf: all. The result is the same
        MaxGPUs (1, 1) double {mustBePositive} = Inf
    end

    methods
        function obj = set.PoolType(obj, value)
            %POOLTYPE Check the value and take over its usual spelling.
            %
            % Syntax
            %   settings.Parallel.PoolType = value
            %
            % Inputs
            %   value - "processes" | "threads". Upper and lower case don't matter.
            %
            % Outputs
            %   obj - Settings group with the new value.

            obj.PoolType = obj.choice(value, ["processes", "threads"], "Parallel.PoolType");
        end
    end
end

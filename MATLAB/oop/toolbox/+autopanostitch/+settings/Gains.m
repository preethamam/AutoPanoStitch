classdef Gains < autopanostitch.settings.SettingsGroup
    %GAINS Settings group: Gain compensation.
    %
    % Settings
    %   Enabled  - One gain per image and color channel
    %   SigmaN   - Standard deviation of the intensity error
    %   SigmaG   - Standard deviation of the gain
    %   PerBlock - With graph-cut seams: one gain per image block as well
    %
    % See also: autopanostitch.Settings

    properties
        % One gain per image and color channel
        Enabled (1, 1) logical = true
        % Standard deviation of the intensity error
        SigmaN (1, 1) double {mustBePositive} = 10
        % Standard deviation of the gain
        SigmaG (1, 1) double {mustBePositive} = 0.1
        % With graph-cut seams: one gain per image block as well
        PerBlock (1, 1) logical = true
    end
end

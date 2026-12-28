classdef Straightening < autopanostitch.settings.SettingsGroup
    %STRAIGHTENING Settings group: Upright panoramas.
    %
    % Settings
    %   Enabled     - Straighten the panoramas of rotating cameras
    %   UpAngles    - Limits of the angle between "up" and the world axis in degrees
    %   MaxRotation - Largest rotation in degrees
    %
    % See also: autopanostitch.Settings

    properties
        % Straighten the panoramas of rotating cameras
        Enabled (1, 1) logical = true
        % Limits of the angle between "up" and the world axis in degrees
        UpAngles (1, 3) double {mustBeNonnegative} = [60, 60, 105]
        % Largest rotation in degrees
        MaxRotation (1, 1) double {mustBeNonnegative} = 90
    end
end

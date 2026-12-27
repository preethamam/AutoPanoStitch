classdef Images < autopanostitch.settings.SettingsGroup
    %IMAGES Settings group: Orientation and size of the images for the alignment.
    %
    % Settings
    %   AutoOrientation - Turn the images upright with their EXIF data
    %   MaxHeight       - Largest image height for the alignment in pixels, Inf: no limit
    %   MaxWidth        - Largest image width for the alignment in pixels, Inf: no limit
    %
    % See also: autopanostitch.Settings

    properties
        % Turn the images upright with their EXIF data
        AutoOrientation (1, 1) logical = true
        % Largest image height for the alignment in pixels, Inf: no limit
        MaxHeight (1, 1) double {mustBePositive} = 800
        % Largest image width for the alignment in pixels, Inf: no limit
        MaxWidth (1, 1) double {mustBePositive} = 800
    end
end

classdef Files < autopanostitch.settings.SettingsGroup
    %FILES Settings group: Folders of the images and results, and the log file.
    %
    % Settings
    %   ImageFolder - Folder that holds one subfolder of images per image set
    %   Subfolder   - Folder inside ImageFolder that holds the image sets, "": ImageFolder itself
    %   SetList     - Text file with one folder per line, inside ImageFolder or complete, "": all folders
    %   SaveFolder  - Folder for the panoramas; must be set if Output.Save is true
    %   WriteLog    - Write the messages of a run to log.txt
    %   LogFolder   - Folder for log.txt, "": SaveFolder
    %
    % See also: autopanostitch.Settings

    properties
        % Folder that holds one subfolder of images per image set
        ImageFolder (1, 1) string = ""
        % Folder inside ImageFolder that holds the image sets, "": ImageFolder itself
        Subfolder (1, 1) string = ""
        % Text file with one folder per line, inside ImageFolder or complete, "": all folders
        SetList (1, 1) string = ""
        % Folder for the panoramas; must be set if Output.Save is true
        SaveFolder (1, 1) string = ""
        % Write the messages of a run to log.txt
        WriteLog (1, 1) logical = true
        % Folder for log.txt, "": SaveFolder
        LogFolder (1, 1) string = ""
    end
end

%% Stitch one image set
% Choose a folder with overlapping images. The panoramas are saved in the
% subfolder "Panoramas" of the current folder and shown in a figure.

folder = uigetdir(pwd, 'Folder with the images');
if isequal(folder, 0), return, end

settings = autopanostitch.Settings();
settings.Files.SaveFolder = fullfile(pwd, 'Panoramas');
settings.Output.Show = true;
settings.Output.ImageNumbers = false;  % no numbers and outlines
settings.Output.ImageOutlines = false;

stitcher = autopanostitch.Stitcher(settings);
panoramas = stitcher.stitch(folder);

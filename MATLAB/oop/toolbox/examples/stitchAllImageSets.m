%% Stitch many image sets
% Click Run. ImageFolder holds one subfolder of images per set. Small sets are
% stitched at the same time. A set that fails does not stop the others.
%
% The settings are listed in "help autopanostitch.settings.Matching" and in the
% other groups of "help autopanostitch.Settings".

%% Path
% Only needed if the toolbox is neither installed nor opened as a project
if isempty(which('autopanostitch.Stitcher'))
    toolboxFolder = fileparts(fileparts(mfilename('fullpath')));
    addpath(toolboxFolder, fullfile(toolboxFolder, 'derived'));
end

%% Settings
% Change these two folders. Use a new SaveFolder for each run, because files of the
% same name are replaced
dataFolder = fullfile(fileparts(mfilename('fullpath')), '..', '..', '..', '..', '..', '..', '..', '..', '..', ...
    'Team Work', 'Team CrackSTITCH');
settings = autopanostitch.Settings();
settings.Files.ImageFolder = fullfile(dataFolder, 'Datasets', 'Generic');
settings.Files.SaveFolder = fullfile(dataFolder, 'Results', 'AutoPanoStitch', ...
    'MATLAB OO Program', 'Global matching 1');
settings.Matching.Pairwise = false;    % false: global matching | true: pairwise, needs no DLL
settings.Panorama.Projection = "auto"; % one name or several: ["planar", "spherical"]
settings.Parallel.ImageSets = "auto";  % 1: one set after another

%% Panoramas
start = tic;
folders = autopanostitch.Stitcher.imageFolders(settings.Files.ImageFolder);
selected = 1:numel(folders);           % numbers of the sets to stitch, for example [3 7 12]
failed = autopanostitch.Stitcher(settings).stitchAll(folders, selected);
fprintf('Failed image sets: %d\n', numel(failed));
if ~isempty(failed), fprintf('Numbers of the failed sets: %s\n', join(string(failed), ', ')); end
fprintf('Total runtime: %f seconds\n', toc(start));

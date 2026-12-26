%//%*************************************************************************%
%//%*                 Automatic Panorama Image Stitcher                     *%
%//%*           Stitches multiple images using feature points               *%
%//%*                                                                       *%
%//%*                    Name: Dr. Preetham Manjunatha                      *%
%//%*               GitHub: https://github.com/preethamam	                *%
%//%*                   Repo Name: AutoPanoStitch                           *%
%//%*                    Rewritten Date: 11/24/2025                         *%
%%***************************************************************************%
%* Citation 1: Automatic Panoramic Image Stitching using Invariant Features.*%
%* M. Brown and D. Lowe. International Journal of Computer Vision. 74(1),   *%
%* pages 59-73, 2007                                                        *%
%*                                                                          *%
%* Citation 2: Recognising Panoramas. M. Brown and D. G. Lowe.              *%
%* International Conference on Computer Vision (ICCV2003). pages 1218-1225, *%
%* Nice, France, 2003.                                                      *%
%****************************************************************************%

%% Start
%--------------------------------------------------------------------------
clear; close all; clc;
warning('on', 'all');

%% Get inputs
%--------------------------------------------------------------------------
inputs;
addpath(genpath(pwd));

%% Parallel workers start
%--------------------------------------------------------------------------
if isempty(gcp('nocreate'))

    if strcmpi(input.parallel.poolType, 'threads')
        parpool('Threads');
    else
        parpool('Processes', min(input.parallel.numWorkers, parcluster('Processes').NumWorkers));
    end

end

% Rendering and saving use the background pool. Starting it takes a few seconds,
% so do it while the images are loaded
parfeval(backgroundPool, @version, 0);

Start = tic;

%% Image sets
%--------------------------------------------------------------------------
imageSets = dir(fullfile(input.files.imageFolder, input.files.subfolder));
imageSets = imageSets([imageSets.isdir] & ~ismember({imageSets.name}, {'.', '..'}));
folders = string(fullfile({imageSets.folder}, {imageSets.name}));

% Log command window output
if input.files.writeLog
    diary off % safe even if diary is not on
    logPath = fullfile(pwd, 'log.txt');
    if isfile(logPath), delete(logPath); end
    diary(logPath)
end

%% Panorama stitcher
%--------------------------------------------------------------------------
selected = 1:numel(folders);
stitchImageSets(input, folders, selected);

%% End
%--------------------------------------------------------------------------
if gpuDeviceCount > 0, reset(gpuDevice); end
fprintf('Total runtime : %f seconds\n', toc(Start));
disp(datetime('now'))
diary off

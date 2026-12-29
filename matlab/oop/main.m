%//%*************************************************************************%
%//%*                 Automatic Panorama Image Stitcher                     *%
%//%*           Stitches multiple images using feature points               *%
%//%*                                                                       *%
%//%*                    Name: Dr. Preetham Manjunatha                      *%
%//%*               GitHub: https://github.com/preethamam	                *%
%//%*                   Repo Name: AutoPanoStitch                           *%
%//%*                    Rewritten Date: 12/26/2026                         *%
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
root = fileparts(mfilename('fullpath'));

if isfolder(fullfile(root, 'toolbox')) % otherwise the toolbox is installed
    addpath(fullfile(root, 'toolbox'), fullfile(root, 'toolbox', 'derived'));
end

run(fullfile(root, 'inputs.m')); % creates the object settings

Start = tic;

%% Image sets
%--------------------------------------------------------------------------
folders = autopanostitch.Stitcher.imageFolders(fullfile(settings.Files.ImageFolder, settings.Files.Subfolder), settings.Files.SetList);

%% Panorama stitcher
%--------------------------------------------------------------------------
selected = 1:numel(folders); % numbers of the image sets, for example [1 28 54]
stitcher = autopanostitch.Stitcher(settings);
failed = stitcher.stitchAll(folders, selected);

%% End
%--------------------------------------------------------------------------
if gpuDeviceCount > 0, reset(gpuDevice); end
fprintf('Failed image sets: %d\n', numel(failed));
if ~isempty(failed), fprintf('Numbers of the failed sets: %s\n', join(string(failed), ', ')); end
fprintf('Total runtime : %f seconds\n', toc(Start));
disp(datetime('now'))

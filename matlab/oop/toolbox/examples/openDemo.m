%% Open the demo
% Opens main.m and inputs.m in the editor. Click Run in main.m to start. The first call
% copies the demo of the installed toolbox to the folder "AutoPanoStitch Demo" in your
% MATLAB folder. Change the copy as you like: it is never replaced. To get a new copy,
% rename or delete that folder and enter openDemo again.

toolboxFolder = fileparts(fileparts(mfilename('fullpath')));
original = fullfile(toolboxFolder, 'demo');

if isfolder(original)
    parent = userpath;
    if isempty(parent), parent = pwd; end
    demoFolder = fullfile(parent, 'AutoPanoStitch Demo');

    if isfolder(demoFolder)
        fprintf('Opened your copy of the demo: %s\n', demoFolder);
    else
        copyfile(original, demoFolder);
        fprintf('Copied the demo to: %s\n', demoFolder);
    end

    cd(demoFolder); % the Run button then starts main.m without a question
else
    demoFolder = fileparts(toolboxFolder); % repository
end

edit(fullfile(demoFolder, 'inputs.m'));
edit(fullfile(demoFolder, 'main.m'));

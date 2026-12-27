function plan = buildfile
    %BUILDFILE Tasks for buildtool: check, test, mex and package.
    %
    % Syntax
    %   buildtool                       % check and test
    %   buildtool check                 % Code Analyzer
    %   buildtool test                  % all tests, one to two minutes
    %   buildtool mex                   % compile the MEX functions
    %   buildtool mex(OpenCV="C:\opencv\build")   % the one of global matching as well
    %   buildtool package               % create release/AutoPanoStitch.mltbx
    %
    % Description
    %   The compiled MEX functions are in the repository, so "mex" is only needed after
    %   a change of the C++ code. It downloads nothing.
    %
    %   "package" collects the toolbox in a temporary folder and adds license.txt,
    %   opencv_world4120.dll from the root folder of the repository, and the demo:
    %   main.m, inputs.m and three images. In this copy, the folders of the author are
    %   replaced and inputs.m gets the default settings. The files of the repository
    %   are not changed. Finally, it checks that the toolbox file is complete.
    %
    % See also: buildtool

    plan = buildplan(localfunctions);
    plan.DefaultTasks = ["check", "test"];
    plan("package").Dependencies = ["check", "test"];
end

function checkTask(context)
    % Find problems with the Code Analyzer
    folder = context.Plan.RootFolder;
    issues = codeIssues(fullfile(folder, ["toolbox", "tests", "buildfile.m", "main.m", "inputs.m"])).Issues;
    if ~isempty(issues), disp(issues(:, ["Location", "Severity", "Description", "LineStart"])); end
    assert(isempty(issues), 'autopanostitch:build:Check', 'The Code Analyzer found %d problem(s).', height(issues));
end

function testTask(context)
    % Run all tests
    results = runtests(fullfile(context.Plan.RootFolder, 'tests'));
    disp(table(results));
    assertSuccess(results);
end

function mexTask(context, options)
    % Compile the MEX functions
    arguments
        context
        options.OpenCV (1, 1) string = "" % folder with include and x64, empty: skip flannKnnMex
    end

    root = context.Plan.RootFolder;
    output = fullfile(root, 'toolbox', 'derived');
    source = @(name) char(fullfile(root, 'cpp', name, name + ".cpp"));
    if ~isfolder(output), mkdir(output); end
    compiler = mex.getCompilerConfigurations('C++', 'Selected');
    assert(~isempty(compiler), 'autopanostitch:build:Compiler', 'No C++ compiler is set up. Run "mex -setup C++".');

    if startsWith(compiler.ShortName, 'MSVC')
        parallelFlags = {'COMPFLAGS=$COMPFLAGS /O2 /openmp'};
    else
        parallelFlags = {'CXXFLAGS=$CXXFLAGS -O3 -fopenmp', 'LDFLAGS=$LDFLAGS -fopenmp'};
    end

    mex('-O', '-outdir', char(output), source("hammingExhaustiveMex"));
    mex('-O', '-outdir', char(output), source("kdTreeMex"));
    mex('-O', parallelFlags{:}, '-outdir', char(output), source("hammingParallelMex"));

    if options.OpenCV == ""
        fprintf(['flannKnnMex was not compiled. It needs an OpenCV 4.12 installation:\n', ...
            '    buildtool mex(OpenCV="C:\\opencv\\build")\n']);
        return
    end

    if ispc
        folders = dir(fullfile(options.OpenCV, 'x64', '*', 'lib', 'opencv_world4120.lib'));
        assert(~isempty(folders), 'autopanostitch:build:OpenCV', 'No opencv_world4120.lib in %s.', options.OpenCV);
        paths = {char("-I" + fullfile(options.OpenCV, 'include')), ['-L', folders(end).folder], '-lopencv_world4120'};
    else
        paths = {char("-I" + fullfile(options.OpenCV, 'include', 'opencv4')), char("-L" + fullfile(options.OpenCV, 'lib')), '-lopencv_world'};
    end

    mex('-O', paths{:}, '-outdir', char(output), source("flannKnnMex"));
end

function packageTask(context)
    % Create the toolbox file from a temporary copy; the files of the repository stay as they are
    root = context.Plan.RootFolder;
    repository = fileparts(fileparts(root));
    library = fullfile(repository, 'opencv_world4120.dll');
    assert(isfile(library), 'autopanostitch:build:Library', '%s is missing.', library);
    assert(dir(library).bytes > 1e6, 'autopanostitch:build:Library', ...
        '%s is only a Git LFS placeholder. Run "git lfs pull" first.', library);

    % Everything that the user gets
    copy = tempname;
    removeCopy = onCleanup(@() rmdir(copy, 's'));
    copyfile(fullfile(root, 'toolbox'), copy);
    copyfile(library, fullfile(copy, 'derived'));
    copyfile(fullfile(root, 'license.txt'), copy);
    copyfile(fullfile(root, 'images', 'Church'), fullfile(copy, 'demo', 'images', 'Church'));
    writeDemo(root, copy);
    writeExample(fullfile(copy, 'examples', 'stitchAllImageSets.m'));
    checkFolders(copy);

    options = matlab.addons.toolbox.ToolboxOptions(copy, '5d0f3a52-7c1e-4c0b-9b1e-2f6c1f0a8e41');
    options.ToolboxName = 'AutoPanoStitch';
    options.ToolboxVersion = '4.0.0';
    options.Summary = 'Automatic panorama stitching';
    options.Description = ['Stitches the images of a folder to one or several panoramas, after Brown and Lowe, ', ...
        '"Automatic Panoramic Image Stitching using Invariant Features" (IJCV 2007).'];
    options.AuthorName = 'Preetham Manjunatha';
    options.ToolboxImageFile = fullfile(root, 'images', 'AutoPanoStitch.png');
    options.ToolboxGettingStartedGuide = fullfile(copy, 'doc', 'GettingStarted.mlx');
    options.ToolboxMatlabPath = fullfile(copy, ["", "derived", "examples"]);
    options.MinimumMatlabRelease = 'R2025b';
    options.OutputFile = fullfile(root, 'release', 'AutoPanoStitch.mltbx');
    if ~isfolder(fullfile(root, 'release')), mkdir(fullfile(root, 'release')); end
    if isfile(options.OutputFile), delete(options.OutputFile); end
    matlab.addons.toolbox.packageToolbox(options);

    try
        checkPackage(options.OutputFile, copy);
    catch ME
        delete(options.OutputFile); % never leave an incomplete file
        rethrow(ME);
    end

    clear removeCopy
    fprintf('Created %s\n', options.OutputFile);
end

function writeDemo(root, copy)
    % main.m and inputs.m for the example images, with the default settings
    addpath(fullfile(root, 'toolbox'));
    settings = [];
    run(fullfile(root, 'inputs.m'));
    defaults = autopanostitch.Settings();
    text = readText(fullfile(root, 'inputs.m'));

    for group = setdiff(string(properties(defaults))', "Files")
        for name = string(properties(defaults.(group)))'
            value = defaults.(group).(name);
            used = settings.(group).(name);
            if isequal(string(used), string(value)), continue, end
            text = setValue(text, group + "." + name, literal(value));
            fprintf('inputs.m of the demo: default value for %s.%s\n', group, name);
        end
    end

    text = regexprep(text, '(?m)^dataFolder\s*=[^;]*;\s*', '');
    text = setValue(text, "Files.ImageFolder", "fullfile(fileparts(mfilename('fullpath')), 'images')");
    text = setValue(text, "Files.Subfolder", "''");
    text = setValue(text, "Files.SaveFolder", "fullfile(userpath, 'AutoPanoStitch Panoramas')");
    text = setValue(text, "Parallel.ImageSets", "1"); % figures need one set after another
    text = setValue(text, "Output.Show", "true");
    writeText(fullfile(copy, 'demo', 'inputs.m'), text);

    text = readText(fullfile(root, 'main.m'));
    text = replaceOnce(text, '(?m)^selected\s*=[^;]*;', "selected = 1:numel(folders);");
    writeText(fullfile(copy, 'demo', 'main.m'), text);
end

function writeExample(file)
    % Ask for the folders instead of using those of the author
    text = readText(file);
    text = regexprep(text, '(?m)^dataFolder\s*=[^;]*;\s*', '');
    text = replaceOnce(text, '(?m)^settings = autopanostitch\.Settings\(\);', strjoin([ ...
        "imageFolder = uigetdir(pwd, 'Folder that holds one subfolder of images per image set');"
        "if isequal(imageFolder, 0), return, end"
        "saveFolder = uigetdir(pwd, 'Folder for the panoramas');"
        "if isequal(saveFolder, 0), return, end"
        "settings = autopanostitch.Settings();"], newline));
    text = replace(text, "% Change these two folders. Use", "% Use");
    text = setValue(text, "Files.ImageFolder", "imageFolder");
    text = setValue(text, "Files.SaveFolder", "saveFolder");
    writeText(file, text);
end

function checkFolders(copy)
    % No file may contain folders of this computer
    files = dir(fullfile(copy, '**', '*.m'));

    for k = 1:numel(files)
        file = fullfile(files(k).folder, files(k).name);
        found = regexp(fileread(file), 'OneDrive|Team Work|Team CrackSTITCH|[A-Za-z]:[\\/]Users', 'match', 'once');
        assert(isempty(found), 'autopanostitch:build:Folders', '%s contains a private folder: %s', files(k).name, found);
    end
end

function checkPackage(file, copy)
    % The toolbox file must contain every file of the copy, unchanged in size
    required = ["license.txt", "demo/main.m", "demo/inputs.m", "demo/images/Church/" + ["08.jpg", "09.jpg", "10.jpg"], ...
        "examples/openDemo.m", "examples/stitchAllImageSets.m", "examples/stitchImageFolder.m", ...
        "doc/GettingStarted.mlx", "+autopanostitch/Stitcher.m", "derived/OPENCV_LICENSES", ...
        "derived/opencv_world4120.dll", "derived/flannKnnMex.mexw64", ...
        "derived/hammingExhaustiveMex.mexw64", "derived/hammingParallelMex.mexw64", ...
        "derived/kdTreeMex.mexw64"];
    unpacked = tempname;
    removeUnpacked = onCleanup(@() rmdir(unpacked, 's'));
    unzip(file, unpacked);
    [names, sizes] = listFiles(copy);
    [packedNames, packedSizes] = listFiles(fullfile(unpacked, 'fsroot'));
    missing = [setdiff(required, packedNames), setdiff(names, packedNames)];
    assert(isempty(missing), 'autopanostitch:build:Incomplete', 'Missing in the toolbox file: %s', strjoin(missing, ', '));
    [~, a, b] = intersect(names, packedNames);
    assert(isequal(sizes(a), packedSizes(b)), 'autopanostitch:build:Incomplete', 'Files in the toolbox file are damaged.');
    fprintf('Checked the toolbox file: %d files, complete.\n', numel(packedNames));
end

function [names, sizes] = listFiles(folder)
    % Names relative to a folder, with "/", and sizes in bytes
    files = dir(fullfile(folder, '**', '*'));
    files = files(~[files.isdir]);
    info = dir(folder); base = string(info(1).folder); % the full name
    names = reshape(replace(extractAfter(string(fullfile({files.folder}, {files.name})), strlength(base) + 1), "\", "/"), 1, []);
    sizes = [files.bytes];
end

function text = setValue(text, name, expression)
    % Replace the value of a setting and keep the comment
    text = replaceOnce(text, "(?m)^settings\." + replace(name, ".", "\.") + "\s*=[^;]*;", "settings." + name + " = " + expression + ";");
end

function text = replaceOnce(text, pattern, new)
    % Replace a statement that must occur exactly once
    count = numel(regexp(text, pattern));
    assert(count == 1, 'autopanostitch:build:Pattern', 'Expected one statement for %s, found %d.', pattern, count);
    text = regexprep(text, pattern, replace(new, ["\", "$"], ["\\", "\$"]));
end

function expression = literal(value)
    % MATLAB code of a value
    if isstring(value) && isscalar(value)
        expression = "'" + value + "'";
    elseif isstring(value)
        expression = "[" + strjoin("""" + value + """", ", ") + "]";
    else
        expression = string(mat2str(value));
    end
end

function text = readText(file)
    % Text with \n as line end
    text = string(replace(fileread(file), sprintf('\r\n'), newline));
end

function writeText(file, text)
    % Write text with Windows line ends
    id = fopen(file, 'w', 'n', 'UTF-8');
    close = onCleanup(@() fclose(id));
    fwrite(id, replace(text, newline, sprintf('\r\n')), 'char');
    clear close
end

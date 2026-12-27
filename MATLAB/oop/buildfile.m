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
    %   buildtool package(Systems=["mexw64", "mexa64", "mexmaca64"])   % for several systems
    %
    % Description
    %   The compiled MEX functions are in the repository, so "mex" is only needed after
    %   a change of the C++ code or on macOS and Linux. It downloads nothing. On macOS and
    %   Linux, cpp/flannKnnMex/buildOpenCv.sh creates the OpenCV folder. The MEX files are
    %   also copied to MATLAB/functional/mex, if that folder exists.
    %
    %   "package" collects the toolbox in a temporary folder and adds license.txt,
    %   opencv_world4120.dll from the root folder of the repository, and the demo:
    %   main.m, inputs.m and three images. In this copy, the folders of the author are
    %   replaced and inputs.m gets the default settings. The files of the repository
    %   are not changed. Finally, it checks that the toolbox file is complete: all MEX
    %   functions for the systems in Systems (file extensions, default: Windows), and for
    %   every other system either all or none of them.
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
        options.OpenCV (1, 1) string = "" % installed OpenCV, empty: skip flannKnnMex
    end

    root = context.Plan.RootFolder;
    output = fullfile(root, 'toolbox', 'derived');
    source = @(name) char(fullfile(root, 'cpp', name, name + ".cpp"));
    if ~isfolder(output), mkdir(output); end
    compiler = mex.getCompilerConfigurations('C++', 'Selected');
    assert(~isempty(compiler), 'autopanostitch:build:Compiler', 'No C++ compiler is set up. Run "mex -setup C++".');

    if ispc
        parallelFlags = {};
    else
        parallelFlags = {'CXXFLAGS=$CXXFLAGS -pthread', 'LDFLAGS=$LDFLAGS -pthread'};
    end

    mex('-O', '-outdir', char(output), source("hammingExhaustiveMex"));
    mex('-O', '-outdir', char(output), source("kdTreeMex"));
    mex('-O', parallelFlags{:}, '-outdir', char(output), source("hammingParallelMex"));

    if options.OpenCV == ""
        fprintf('flannKnnMex was not compiled. It needs OpenCV 4.12: buildtool mex(OpenCV="folder"), see README.md.\n');
    else
        libraries = openCvFlags(options.OpenCV);
        mex('-O', libraries{:}, '-outdir', char(output), source("flannKnnMex"));
    end

    copyToFunctional(output, fullfile(fileparts(root), 'functional', 'mex'));
end

function flags = openCvFlags(folder)
    % Arguments of mex that link OpenCV: the DLL on Windows, static libraries elsewhere
    assert(isfolder(folder), 'autopanostitch:build:OpenCV', 'No folder %s.', folder);
    folder = dir(folder);
    folder = folder(1).folder; % full name: compilers do not know "~"

    if ispc
        found = dir(fullfile(folder, 'x64', '*', 'lib', 'opencv_world4120.lib'));
        assert(~isempty(found), 'autopanostitch:build:OpenCV', 'No opencv_world4120.lib in %s.', folder);
        flags = {char("-I" + fullfile(folder, 'include')), ['-L', found(end).folder], '-lopencv_world4120'};
        return
    end

    % A library must come before those that it uses
    names = fullfile(folder, 'lib', "libopencv_" + ["features2d", "imgproc", "flann", "core"] + ".a");
    assert(all(isfile(names)), 'autopanostitch:build:OpenCV', ...
        'No static OpenCV libraries in %s. Create them with cpp/flannKnnMex/buildOpenCv.sh.', folder);
    others = dir(fullfile(folder, 'lib', 'opencv4', '3rdparty', '*.a'));
    names = [names, reshape(string(fullfile({others.folder}, {others.name})), 1, [])];
    flags = {char("-I" + fullfile(folder, 'include', 'opencv4')), 'CXXFLAGS=$CXXFLAGS -pthread', ...
        'LDFLAGS=$LDFLAGS -pthread', char("LINKLIBS=$LINKLIBS " + strjoin("""" + names + """"))};
    if ~ismac, flags{end} = [flags{end}, ' -ldl']; end
end

function copyToFunctional(output, folder)
    % The functional version uses the same MEX functions with other names
    if ~isfolder(folder), return, end
    names = ["flannKnnMex", "flann_knn_win"; "hammingExhaustiveMex", "nearest2HammingExhaustiveMEX"; ...
        "hammingParallelMex", "nearest2HammingExhaustiveOMPMEX"; "kdTreeMex", "nearest2KDTreeMEX"];

    for k = 1:height(names)
        file = fullfile(output, names(k, 1) + "." + mexext);
        if isfile(file), copyfile(file, fullfile(folder, names(k, 2) + "." + mexext)); end
    end

end

function packageTask(context, options)
    % Create the toolbox file from a temporary copy; the files of the repository stay as they are
    arguments
        context
        options.Systems (1, :) string {mustBeMember(options.Systems, ["mexw64", "mexa64", "mexmaca64", "mexmaci64"])} = "mexw64"
    end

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
    systems = checkSystems(fullfile(copy, 'derived'), options.Systems);

    toolbox = matlab.addons.toolbox.ToolboxOptions(copy, '5d0f3a52-7c1e-4c0b-9b1e-2f6c1f0a8e41');
    toolbox.ToolboxName = 'AutoPanoStitch';
    toolbox.ToolboxVersion = '4.0.0';
    toolbox.Summary = 'Automatic panorama stitching';
    toolbox.Description = ['Stitches the images of a folder to one or several panoramas, after Brown and Lowe, ', ...
        '"Automatic Panoramic Image Stitching using Invariant Features" (IJCV 2007).'];
    toolbox.AuthorName = 'Preetham Manjunatha';
    toolbox.ToolboxImageFile = fullfile(root, 'images', 'AutoPanoStitch.png');
    toolbox.ToolboxGettingStartedGuide = fullfile(copy, 'doc', 'GettingStarted.mlx');
    toolbox.ToolboxMatlabPath = fullfile(copy, ["", "derived", "examples"]);
    toolbox.MinimumMatlabRelease = 'R2025b';
    toolbox.OutputFile = fullfile(root, 'release', 'AutoPanoStitch.mltbx');
    if ~isfolder(fullfile(root, 'release')), mkdir(fullfile(root, 'release')); end
    if isfile(toolbox.OutputFile), delete(toolbox.OutputFile); end
    matlab.addons.toolbox.packageToolbox(toolbox);

    try
        checkPackage(toolbox.OutputFile, copy, systems);
    catch ME
        delete(toolbox.OutputFile); % never leave an incomplete file
        rethrow(ME);
    end

    clear removeCopy
    fprintf('Created %s\nMEX functions for: %s\n', toolbox.OutputFile, strjoin(systems, ', '));
end

function names = mexFunctions
    % Names of all MEX functions
    names = ["flannKnnMex", "hammingExhaustiveMex", "hammingParallelMex", "kdTreeMex"];
end

function systems = checkSystems(folder, required)
    % MEX file extensions of all systems in the folder. Each system must have every function
    systems = strings(1, 0);

    for extension = ["mexw64", "mexa64", "mexmaca64", "mexmaci64"]
        files = mexFunctions() + "." + extension;
        found = isfile(fullfile(folder, files));
        if ~any(found) && ~ismember(extension, required), continue, end
        assert(all(found), 'autopanostitch:build:Systems', ...
            'Missing in toolbox/derived: %s. Compile them on that system with "buildtool mex(OpenCV=...)".', strjoin(files(~found), ', '));
        systems(end + 1) = extension; %#ok<AGROW>
    end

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

function checkPackage(file, copy, systems)
    % The toolbox file must contain every file of the copy, unchanged in size
    required = ["license.txt", "demo/main.m", "demo/inputs.m", "demo/images/Church/" + ["08.jpg", "09.jpg", "10.jpg"], ...
        "examples/openDemo.m", "examples/stitchAllImageSets.m", "examples/stitchImageFolder.m", ...
        "doc/GettingStarted.mlx", "+autopanostitch/Stitcher.m", "derived/OPENCV_LICENSES", ...
        "derived/opencv_world4120.dll"];
    mexFiles = "derived/" + mexFunctions() + "." + systems';
    required = [required, mexFiles(:)'];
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

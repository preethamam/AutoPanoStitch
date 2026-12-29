function folders = imageSetFolders(files)
    %IMAGESETFOLDERS Folders of the image sets.
    %
    % Syntax
    %   folders = imageSetFolders(files)
    %
    % Description
    %   Without a list, these are all folders in the image folder. A list is a text file
    %   with one folder per line, relative to the image folder or complete. Empty lines
    %   and lines that start with # are left out.
    %
    % Inputs
    %   files - Settings group input.files. Uses imageFolder, subfolder and setList.
    %
    % Outputs
    %   folders - 1-by-S string array, sorted by name or in the order of the list.
    %
    % See also: main, stitchImageSets

    arguments
        files (1, 1) struct
    end

    root = string(fullfile(files.imageFolder, files.subfolder));

    if strlength(files.setList) == 0
        found = dir(root);
        found = found([found.isdir] & ~ismember({found.name}, {'.', '..'}));
        folders = reshape(string(fullfile({found.folder}, {found.name})), 1, []);
        return
    end

    assert(isfile(files.setList), 'AutoPanoStitch:setList', 'There is no list of image sets %s.', files.setList);
    text = erase(string(fileread(files.setList, 'Encoding', 'UTF-8')), char(65279)); % byte order mark
    lines = strip(splitlines(text));
    folders = strings(1, 0);

    for k = 1:numel(lines)
        if lines(k) == "" || startsWith(lines(k), "#"), continue, end
        folder = regexprep(replace(lines(k), "\", "/"), '(?<=[^/:])/+$', ''); % the name is the last part
        isComplete = startsWith(folder, "/") || ~isempty(regexp(folder, '^[A-Za-z]:', 'once'));
        if ~isComplete, folder = fullfile(root, folder); end
        assert(isfolder(folder), 'AutoPanoStitch:setList', '%s, line %d: there is no folder %s.', files.setList, k, folder);
        folders(end + 1) = folder; %#ok<AGROW>
    end

end

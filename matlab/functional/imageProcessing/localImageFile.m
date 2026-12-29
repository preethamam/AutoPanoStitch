function [file, removeFile] = localImageFile(source, index)
    %LOCALIMAGEFILE File that imread can open for an image of a set.
    %
    % Syntax
    %   [file, removeFile] = localImageFile(source, index)
    %
    % Description
    %   imread needs a file. An image in a container is therefore copied to a temporary
    %   file with the same bytes; a loose image is used where it is.
    %
    % Inputs
    %   source - Struct from imageSource.
    %   index  - Number of the image.
    %
    % Outputs
    %   file       - File name.
    %   removeFile - onCleanup object that deletes the temporary file; [] for a loose
    %                image. Keep it as long as the file is needed.
    %
    % See also: imageSource, loadImages

    arguments
        source (1, 1) struct
        index (1, 1) double {mustBeInteger, mustBePositive}
    end

    container = source.files(index);
    name = source.names(index);
    file = char(container);
    removeFile = [];
    if strcmp(source.kind, 'files'), return, end

    start = source.starts(index); count = source.sizes(index);
    assert(count > 0, 'AutoPanoStitch:noImageData', 'The image %s in %s has no data.', name, container);

    if strcmp(source.kind, 'hdf5')
        content = h5read(container, '/data', start + 1, count);
    else
        id = fopen(container, 'r');
        assert(id >= 0, 'AutoPanoStitch:arrowFile', 'Cannot open the Arrow file %s.', container);
        closeFile = onCleanup(@() fclose(id));
        fseek(id, start, 'bof');
        content = fread(id, count, '*uint8');
    end

    assert(numel(content) == count, 'AutoPanoStitch:noImageData', ...
        'The image %s in %s is incomplete.', name, container);
    [~, ~, extension] = fileparts(name);
    file = [tempname, char(extension)];
    removeFile = onCleanup(@() delete(file));
    id = fopen(file, 'w');
    assert(id >= 0, 'AutoPanoStitch:temporaryFile', 'Cannot write the temporary file %s.', file);
    written = fwrite(id, content);
    fclose(id);
    assert(written == count, 'AutoPanoStitch:temporaryFile', 'The disk of the temporary files is full: %s', file);
end

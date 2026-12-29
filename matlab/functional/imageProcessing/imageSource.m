function source = imageSource(folder)
    %IMAGESOURCE Find the images of a set: loose files, an HDF5 file or Arrow files.
    %
    % Syntax
    %   source = imageSource(folder)
    %
    % Description
    %   Loose images come first, then an HDF5 file (.h5, .hdf5), then Arrow files
    %   (.arrow), also those in a subfolder named train. The containers hold the
    %   original image files byte for byte, so an image gives the same pixels wherever
    %   it is stored. Only names and positions are read here.
    %
    % Inputs
    %   folder - Folder of the image set.
    %
    % Outputs
    %   source - Struct with the fields
    %              kind   - 'files' | 'hdf5' | 'arrow'
    %              names  - 1-by-N string array of file names, sorted without regard to
    %                       case; empty if the folder has no images
    %              files  - 1-by-N string array: image file or container of each image
    %              starts - 1-by-N positions of the first byte in a container, from 0
    %              sizes  - 1-by-N sizes in bytes.
    %
    % Notes
    %   - An HDF5 file has the datasets data (all files one after another), offsets
    %     (start of each file and end of the last one) and names.
    %   - Several Arrow files are the parts of one set. Files that start with "cache-"
    %     are intermediate results of Hugging Face and left out.
    %
    % See also: loadImages, localImageFile, arrowImages

    arguments
        folder {mustBeTextScalar, mustBeFolder}
    end

    formats = imformats;
    found = listFiles(folder, "." + string([formats.ext]));

    if ~isempty(found)
        [~, names, extensions] = fileparts(found);
        source = makeSource('files', names + extensions, found, zeros(size(found)), zeros(size(found)));
        return
    end

    found = listFiles(folder, [".h5", ".hdf5"]);

    if ~isempty(found)
        assert(isscalar(found), 'AutoPanoStitch:severalHdf5Files', ...
            'There are several HDF5 files in %s: only one is allowed.', folder);
        source = hdf5Source(found);
        return
    end

    for place = [string(folder), fullfile(string(folder), "train")]
        found = listFiles(place, ".arrow");
        [~, names] = fileparts(found);
        found = found(~startsWith(names, "cache-"));
        if ~isempty(found), break, end
    end

    source = arrowSource(found);
end

function files = listFiles(folder, extensions)
    %LISTFILES Files of a folder with some extensions, sorted by name.
    %
    % Syntax
    %   files = listFiles(folder, extensions)
    %
    % Inputs
    %   folder     - Folder; it may be missing.
    %   extensions - String array of lower-case extensions with the point.
    %
    % Outputs
    %   files - 1-by-N string array of full names.

    arguments
        folder (1, 1) string
        extensions (1, :) string
    end

    files = strings(1, 0);
    if ~isfolder(folder), return, end
    found = dir(folder);
    found = found(~[found.isdir]);
    if isempty(found), return, end
    names = reshape(string({found.name}), 1, []);
    [~, ~, endings] = fileparts(names);
    names = names(ismember(lower(endings), extensions));
    if isempty(names), return, end
    files = fullfile(string(found(1).folder), names(nameOrder(names)));
end

function order = nameOrder(names)
    %NAMEORDER Order of file names without regard to case, as Windows sorts them.
    %
    % Syntax
    %   order = nameOrder(names)
    %
    % Inputs
    %   names - 1-by-N string array.
    %
    % Outputs
    %   order - N-by-1 positions of the sorted names.

    arguments
        names (1, :) string
    end

    [~, order] = sortrows([upper(names); names]');
end

function source = makeSource(kind, names, files, starts, sizes)
    %MAKESOURCE Struct of imageSource with sorted images.
    %
    % Syntax
    %   source = makeSource(kind, names, files, starts, sizes)
    %
    % Inputs
    %   kind   - 'files' | 'hdf5' | 'arrow'.
    %   names  - 1-by-N file names.
    %   files  - 1-by-N image files or containers.
    %   starts - 1-by-N positions in the container.
    %   sizes  - 1-by-N sizes in bytes.
    %
    % Outputs
    %   source - Struct, see imageSource.

    arguments
        kind {mustBeTextScalar}
        names (1, :) string
        files (1, :) string
        starts (1, :) double
        sizes (1, :) double
    end

    order = nameOrder(names);
    source = struct('kind', kind, 'names', names(order), 'files', files(order), ...
        'starts', starts(order), 'sizes', sizes(order));
end

function source = hdf5Source(file)
    %HDF5SOURCE Names and positions of the images in an HDF5 file.
    %
    % Syntax
    %   source = hdf5Source(file)
    %
    % Inputs
    %   file - HDF5 file.
    %
    % Outputs
    %   source - Struct, see imageSource.

    arguments
        file (1, 1) string
    end

    try
        offsets = reshape(double(h5read(file, '/offsets')), 1, []);
        names = reshape(string(h5read(file, '/names')), 1, []);
        total = prod(h5info(file, '/data').Dataspace.Size);
    catch ME
        error('AutoPanoStitch:hdf5File', '%s needs the datasets data, offsets and names: %s', file, ME.message);
    end

    assert(numel(offsets) == numel(names) + 1 && all(diff([0, offsets, total]) >= 0), 'AutoPanoStitch:hdf5File', ...
        'The offsets in %s do not fit to its data and names.', file);
    source = makeSource('hdf5', names, repmat(file, size(names)), offsets(1:end - 1), diff(offsets));
end

function source = arrowSource(files)
    %ARROWSOURCE Names and positions of the images in Arrow files.
    %
    % Syntax
    %   source = arrowSource(files)
    %
    % Inputs
    %   files - 1-by-F Arrow files in the order of their rows; can be empty.
    %
    % Outputs
    %   source - Struct, see imageSource.

    arguments
        files (1, :) string
    end

    names = strings(1, 0); containers = strings(1, 0); starts = zeros(1, 0); sizes = zeros(1, 0);

    for file = files
        [newNames, newStarts, newSizes] = arrowImages(file);
        names = [names, newNames]; %#ok<AGROW>
        containers = [containers, repmat(file, size(newNames))]; %#ok<AGROW>
        starts = [starts, newStarts]; %#ok<AGROW>
        sizes = [sizes, newSizes]; %#ok<AGROW>
    end

    % Only the file name counts; a row without one gets its number
    names = regexprep(names, '^.*[/\\]', '');
    unnamed = find(names == "");
    names(unnamed) = compose("%06d", unnamed);
    source = makeSource('arrow', names, containers, starts, sizes);
end

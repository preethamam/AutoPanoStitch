function stitchImageSets(input, folders, selected)
    %STITCHIMAGESETS Stitch several image sets, one by one or at the same time.
    %
    % Syntax
    %   stitchImageSets(input, folders, selected)
    %
    % Description
    %   With input.parallel.imageSets = 1, the sets are stitched one after another,
    %   and each uses all workers. Otherwise small sets are stitched at the same
    %   time, one per worker: up to input.parallel.imageSets, or with 'auto' two per
    %   GPU if the free RAM allows it. Sets with more than input.parallel.largeSet
    %   images are always stitched alone, after the small ones.
    %
    % Inputs
    %   input    - Settings struct (see inputs.m). Uses parallel.
    %   folders  - String array with the folders of all image sets.
    %   selected - Numbers of the sets to stitch (positions in folders).
    %
    % Notes
    %   - Sets stitched at the same time print their messages together when they are
    %     done, use one GPU each and are not displayed. If one of them fails, a
    %     warning is printed and the others continue.
    %
    % See also: main, stitchImageSet

    arguments
        input (1, 1) struct
        folders (:, 1) string
        selected (1, :) double {mustBeInteger, mustBePositive}
    end

    atOnce = input.parallel.imageSets;
    if strcmpi(atOnce, 'auto'), atOnce = automaticNumber(); end
    small = [];

    if atOnce > 1
        numImages = arrayfun(@countImages, folders(selected));
        [numImages, order] = sort(numImages, 'descend'); % long ones first
        small = reshape(selected(order(numImages <= input.parallel.largeSet)), 1, []);
        selected = setdiff(selected, small, 'stable');
    end

    if ~isempty(small)
        threads = max(1, floor(maxNumCompThreads / atOnce));
        reports = parallel.pool.DataQueue;
        afterEach(reports, @(text) fprintf('%s', text));

        parfor (k = 1:numel(small), atOnce)
            send(reports, stitchOnWorker(input, folders(small(k)), small(k), threads));
        end

    end

    for number = selected
        stitchImageSet(input, folders(number), number);
    end

end

function count = countImages(folder)
    %COUNTIMAGES Number of images of a set.
    %
    % Syntax
    %   count = countImages(folder)
    %
    % Inputs
    %   folder - Folder of the image set.
    %
    % Outputs
    %   count - Number of images, 0 if they cannot be read.

    arguments
        folder (1, 1) string
    end

    try
        count = numel(imageSource(folder).names);
    catch
        count = 0; % the error is reported when the set is stitched
    end

end

function number = automaticNumber()
    %AUTOMATICNUMBER Number of image sets that suits the GPUs and the free RAM.
    %
    % Syntax
    %   number = automaticNumber()
    %
    % Description
    %   Two sets per GPU, or two without a GPU, but not more than fit into the
    %   free RAM with 5 GB each (2-5 GB were measured per worker).
    %
    % Outputs
    %   number - Number of sets, at least 1.
    %
    % Notes
    %   - The RAM is checked on Windows only, where MATLAB can read it.

    number = 2 * max(1, gpuDeviceCount);
    if ~ispc, return, end

    [~, system] = memory;
    freeGB = system.PhysicalMemory.Available / 2 ^ 30;
    fitting = max(1, floor(freeGB / 5));

    if fitting < number
        fprintf('%.0f GB of RAM are free: stitching %d image set(s) at the same time instead of %d.\n', ...
            freeGB, fitting, number);
        number = fitting;
    end

end

function text = stitchOnWorker(input, folder, number, threads)
    %STITCHONWORKER Stitch one set on a worker and collect its messages.
    %
    % Syntax
    %   text = stitchOnWorker(input, folder, number, threads)
    %
    % Inputs
    %   input   - Settings struct.
    %   folder  - Folder of the image set.
    %   number  - Number of the set.
    %   threads - Number of computational threads for this worker.
    %
    % Outputs
    %   text - Command window output of the set.

    arguments
        input (1, 1) struct
        folder (1, 1) string
        number (1, 1) double
        threads (1, 1) double
    end

    input.parallel.maxGPUs = 1;
    input.output.show = false;

    if gpuDeviceCount > 0
        % Free unused GPU memory at once, because several workers share a GPU
        device = gpuDevice;
        policy = device.CachePolicy;
        device.CachePolicy = 'minimum';
        restorePolicy = onCleanup(@() setCachePolicy(device, policy));
    end

    previous = maxNumCompThreads(threads); % workers start with one thread
    restore = onCleanup(@() maxNumCompThreads(previous));

    try
        text = evalc('stitchImageSet(input, folder, number);');
    catch ME
        text = sprintf('Warning: image set %d (%s) failed: %s\n\n', number, folder, ...
            getReport(ME, 'extended', 'hyperlinks', 'off'));
    end

end

function setCachePolicy(device, policy)
    %SETCACHEPOLICY Set how much unused memory MATLAB keeps on a GPU.
    %
    % Syntax
    %   setCachePolicy(device, policy)
    %
    % Inputs
    %   device - GPU device object.
    %   policy - 'minimum' | 'balanced' | 'maximum'.

    arguments
        device (1, 1)
        policy {mustBeTextScalar}
    end

    device.CachePolicy = policy;
end

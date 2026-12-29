classdef Stitcher < handle
    %STITCHER Stitches the panoramas of one or several image sets.
    %
    % Syntax
    %   stitcher = autopanostitch.Stitcher(settings)
    %   stitcher.stitch(folder)
    %   panoramas = stitcher.stitch(folder, number)
    %   failed = stitcher.stitchAll(folders, selected)
    %
    % Description
    %   Runs the whole pipeline: features, matching, image matching, bundle
    %   adjustment, straightening, rendering and saving.
    %
    % Inputs
    %   settings - Settings object (default: the default values).
    %
    % Example
    %   settings = autopanostitch.Settings();
    %   settings.Files.SaveFolder = "C:\Panoramas";
    %   autopanostitch.Stitcher(settings).stitch("C:\Pictures\Church");
    %
    % See also: autopanostitch.Settings, autopanostitch.Panorama

    properties (SetAccess = immutable)
        Settings (1, 1) autopanostitch.Settings
    end

    properties (Access = private)
        Matcher
        ImageMatcher
        Adjuster
        Straightener
        Writer
        Log
    end

    methods
        function obj = Stitcher(settings)
            arguments
                settings (1, 1) autopanostitch.Settings = autopanostitch.Settings()
            end

            obj.Settings = settings;
            obj.Log = autopanostitch.utils.MessageLog(true); % prints
            obj.Matcher = autopanostitch.matching.FeatureMatcher.create(settings);
            obj.ImageMatcher = autopanostitch.verification.ImageMatcher(settings.Verification, obj.Log);
            obj.Adjuster = autopanostitch.adjustment.BundleAdjuster.create(settings, obj.Log);
            obj.Straightener = autopanostitch.straightening.Straightener(settings.Straightening, obj.Log);
            obj.Writer = autopanostitch.output.PanoramaWriter(settings, obj.Log);
        end

        function panoramas = stitch(obj, folder, number)
            %STITCH Stitch the panoramas of one image set.
            %
            % Syntax
            %   obj.stitch(folder)
            %   obj.stitch(folder, number)
            %   panoramas = obj.stitch(...)
            %
            % Inputs
            %   folder - Folder with the images of the set. Its name is used in the names
            %            of the saved files.
            %   number - Number of the set for the file names (default 1).
            %
            % Outputs
            %   panoramas - 1-by-P Panorama array. Ask for it only if you need the
            %               pictures, because they stay in memory.

            arguments
                obj (1, 1)
                folder (1, 1) string {mustBeFolder}
                number (1, 1) double {mustBeInteger, mustBePositive} = 1
            end

            total = tic;
            settings = obj.Settings;
            [~, name, extension] = fileparts(folder);
            obj.Log.add('Image number: %i | Current folder: %s\n', number, name + extension);
            obj.Log.add('Camera motion: %s | Panorama projection: %s\n', settings.Panorama.CameraMotion, ...
                strjoin(settings.Panorama.Projection, ', '));

            obj.startPool();

            stage = tic;
            imageSet = autopanostitch.images.ImageSet.load(folder, settings);
            obj.Log.add('Loaded %d images (+ features): %f seconds\n', numel(imageSet.Images), toc(stage));

            stage = tic;
            pairs = obj.Matcher.match(imageSet.Images);
            imageSet = imageSet.withoutDescriptors();
            obj.Log.add('Matched features: %f seconds\n', toc(stage));

            stage = tic;
            [links, components, putative] = obj.ImageMatcher.match(imageSet.Images, pairs);
            clear pairs
            obj.Log.add('Matched images: %f seconds\n', toc(stage));
            viewer = autopanostitch.output.MatchViewer();
            if settings.Verification.ShowMatches, viewer.showMatches(imageSet.Images, putative, links); end
            if settings.Verification.ShowGraph, viewer.showGraph(links, numel(components)); end

            stage = tic;
            panoramas = obj.Adjuster.adjustAll(imageSet.Images, links, components);
            obj.Log.add('Recognized panoramas and performed bundle adjustment: %f seconds\n', toc(stage));

            stage = tic;
            panoramas = obj.Straightener.straighten(panoramas);
            obj.Log.add('Automatic panorama straightening: %f seconds\n', toc(stage));

            stage = tic;
            obj.Log.add('%s', autopanostitch.utils.Gpu.memoryReport(sprintf('Before dataset %d', number)));
            panoramas = obj.draw(imageSet, panoramas, number, nargout > 0);
            obj.Log.add('%s', autopanostitch.utils.Gpu.memoryReport(sprintf('After dataset %d', number)));
            obj.Log.add('Rendering, saving and display time: %f seconds\n', toc(stage));

            line = repmat('-', 1, 88);
            obj.Log.add('%s\nTotal runtime (stitching): %f seconds\n%s\n\n', line, toc(total), line);
        end

        function failed = stitchAll(obj, folders, selected)
            %STITCHALL Stitch several image sets, one by one or at the same time.
            %
            % Syntax
            %   obj.stitchAll(folders)
            %   obj.stitchAll(folders, selected)
            %   failed = obj.stitchAll(...)
            %
            % Description
            %   Small sets are stitched at the same time, one per worker, and sets with more
            %   than Parallel.LargeSet images alone with all workers. An image set that
            %   fails gives a warning, and the others continue.
            %
            % Inputs
            %   folders  - String array with the folders of all image sets.
            %   selected - Numbers of the sets to stitch (default: all).
            %
            % Outputs
            %   failed - 1-by-F numbers of the sets that stopped with an error.

            arguments
                obj (1, 1)
                folders (1, :) string
                selected (1, :) double {mustBeInteger, mustBePositive} = 1:numel(folders)
            end

            settings = obj.Settings;
            stopLog = obj.startLog(); %#ok<NASGU>
            obj.startPool();
            atOnce = settings.Parallel.ImageSets;
            if ~isnumeric(atOnce), atOnce = obj.automaticNumber(); end
            small = zeros(1, 0);
            failed = zeros(1, 0);

            if atOnce > 1
                numImages = arrayfun(@autopanostitch.images.ImageSource.count, folders(selected));
                [numImages, order] = sort(numImages, 'descend'); % long ones first
                small = reshape(selected(order(numImages <= settings.Parallel.LargeSet)), 1, []);
                selected = setdiff(selected, small, 'stable');
            end

            if ~isempty(small)
                threads = max(1, floor(maxNumCompThreads / atOnce));
                reports = parallel.pool.DataQueue;
                afterEach(reports, @(text) fprintf('%s', text));
                stopped = false(1, numel(small));

                parfor (k = 1:numel(small), atOnce)
                    [text, stopped(k)] = autopanostitch.Stitcher.stitchOnWorker(settings, folders(small(k)), small(k), threads); %#ok<PFBNS>
                    send(reports, text);
                end

                failed = small(stopped);
            end

            for number = selected

                try
                    obj.stitch(folders(number), number);
                catch ME
                    obj.Log.add('%s', obj.failureText(ME, folders(number), number));
                    failed(end + 1) = number; %#ok<AGROW>
                end
            end

            failed = sort(failed);
        end
    end

    methods (Static)
        function folders = imageFolders(folder, list)
            %IMAGEFOLDERS Folders of the image sets.
            %
            % Syntax
            %   folders = Stitcher.imageFolders(folder)
            %   folders = Stitcher.imageFolders(folder, list)
            %
            % Description
            %   Without a list, these are all folders inside a folder. A list is a text file
            %   with one folder per line, relative to that folder or complete. Empty lines and
            %   lines that start with # are left out.
            %
            % Inputs
            %   folder - Folder that holds one subfolder per image set.
            %   list   - Text file (default: "", all folders).
            %
            % Outputs
            %   folders - 1-by-S string array, sorted by name or in the order of the list.

            arguments
                folder (1, 1) string
                list (1, 1) string = ""
            end

            if list == ""
                mustBeFolder(folder);
                found = dir(folder);
                found = found([found.isdir] & ~ismember({found.name}, {'.', '..'}));
                folders = reshape(string(fullfile({found.folder}, {found.name})), 1, []);
                return
            end

            assert(isfile(list), 'autopanostitch:Stitcher:SetList', 'There is no list of image sets %s.', list);
            text = erase(string(fileread(list, 'Encoding', 'UTF-8')), char(65279)); % byte order mark
            lines = strip(splitlines(text));
            folders = strings(1, 0);

            for k = 1:numel(lines)
                if lines(k) == "" || startsWith(lines(k), "#"), continue, end
                name = regexprep(replace(lines(k), "\", "/"), '(?<=[^/:])/+$', ''); % the name is the last part
                isComplete = startsWith(name, "/") || ~isempty(regexp(name, '^[A-Za-z]:', 'once'));
                if ~isComplete, name = fullfile(folder, name); end
                assert(isfolder(name), 'autopanostitch:Stitcher:SetList', '%s, line %d: there is no folder %s.', list, k, name);
                folders(end + 1) = name; %#ok<AGROW>
            end
        end
    end

    methods (Access = private)
        function panoramas = draw(obj, imageSet, panoramas, setNumber, keepPictures)
            %DRAW Render, save and show the panoramas of an image set.
            %
            % Syntax
            %   panoramas = obj.draw(imageSet, panoramas, setNumber, keepPictures)
            %
            % Inputs
            %   imageSet     - ImageSet object.
            %   panoramas    - Panorama array.
            %   setNumber    - Number of the image set for the file names.
            %   keepPictures - true: return the pictures as well.
            %
            % Outputs
            %   panoramas - The input, with Pictures if they are kept.

            arguments
                obj (1, 1)
                imageSet (1, 1) autopanostitch.images.ImageSet
                panoramas (1, :) autopanostitch.Panorama
                setNumber (1, 1) double
                keepPictures (1, 1) logical
            end

            for p = 1:numel(panoramas)
                if obj.Settings.Output.Show, close all, end
                [pictures, isComplete] = obj.drawPanorama(imageSet, panoramas(p), setNumber, keepPictures);
                if keepPictures, panoramas(p).Pictures = pictures; end
                obj.Log.add('\n');
                if ~isComplete, return, end % the memory is too small
            end
        end

        function [pictures, isComplete] = drawPanorama(obj, imageSet, panorama, setNumber, keepPictures)
            %DRAWPANORAMA Render one panorama in all projections of the settings.
            %
            % Syntax
            %   [pictures, isComplete] = obj.drawPanorama(imageSet, panorama, setNumber, keepPictures)
            %
            % Description
            %   A picture is cropped, annotated, saved and shown right after it is
            %   rendered, and its memory is then released.
            %
            % Inputs
            %   imageSet     - ImageSet object.
            %   panorama     - Panorama object.
            %   setNumber    - Number of the image set for the file names.
            %   keepPictures - true: return the pictures as well.
            %
            % Outputs
            %   pictures   - Struct with one field per projection, see Panorama.
            %   isComplete - false: the memory is too small.

            arguments
                obj (1, 1)
                imageSet (1, 1) autopanostitch.images.ImageSet
                panorama (1, 1) autopanostitch.Panorama
                setNumber (1, 1) double
                keepPictures (1, 1) logical
            end

            settings = obj.Settings;
            pictures = struct(); isComplete = true;
            members = imageSet.Images(panorama.ImageIndices);
            cameras = panorama.Cameras;
            pixels = {members.Pixels};

            if settings.Panorama.FullSize
                % Aligned on the reduced images, rendered from the original ones
                pixels = {members.Original};
                cameras = cameras.scaledTo(panorama.Reference, vertcat(members.Size), ...
                    autopanostitch.rendering.PanoramaRenderer.sizesOf(pixels));
            end

            annotate = settings.Output.Save || keepPictures;
            options = autopanostitch.rendering.RenderOptions.fromSettings(settings, cameras(panorama.Reference).F);
            renderer = autopanostitch.rendering.PanoramaRenderer(options, obj.Log);
            motion = panorama.usedCameraMotion(settings.Panorama.CameraMotion);
            label = motion;
            if settings.Panorama.CameraMotion == "auto", label = "auto (" + motion + ")"; end
            fileEnd = sprintf("_%s_%d_%d_%s", motion, setNumber, panorama.Number, imageSet.Name);
            projections = obj.requestedProjections(panorama.IsPlanar);

            drawn = struct(); % first name of a projection -> name that its picture is stored under
            files = struct(); % name -> files with its picture

            for k = 1:numel(projections)
                name = projections(k);
                obj.Log.add('\nPanorama %d | Camera motion: %s | Projection %d of %d: %s\n', ...
                    panorama.Number, label, k, numel(projections), name);

                % Second names, such as "equirectangular" for "spherical", give the same
                % picture. A planar panorama of 180 deg or more was drawn as cylindrical
                first = obj.firstName(name);

                if isfield(drawn, first)
                    source = drawn.(first);
                    obj.Log.add('Same picture as %s\n', source);

                    if obj.firstName(source) == first && name ~= source
                        obj.Writer.copyFiles(files.(source), source, name);
                        if keepPictures, pictures.(name) = pictures.(source); end
                    end

                    continue
                end

                result = renderer.render(pixels, cameras, name, panorama.Reference);

                if isempty(result.panorama)
                    warning('autopanostitch:Stitcher:Skipped', ...
                        'Panorama skipped due to insufficient memory for %s frame.', name);
                    isComplete = false;
                    return
                end

                name = result.projection; % "auto" and wide planar panoramas get another one
                drawn.(first) = name;
                drawn.(obj.firstName(name)) = name;
                annotated = [];
                if annotate, annotated = obj.Writer.annotate(result); end
                [files.(name), cropped] = obj.Writer.save(result.panorama, annotated, name, fileEnd);
                if settings.Output.Show, obj.show(result.panorama, name); end

                if keepPictures
                    pictures.(name) = struct('panorama', result.panorama, 'annotated', annotated, 'cropped', cropped);
                end

                clear result annotated cropped % before the next one is rendered
            end
        end

        function projections = requestedProjections(obj, isFlat)
            %REQUESTEDPROJECTIONS Projections to render.
            %
            % Syntax
            %   projections = obj.requestedProjections(isFlat)
            %
            % Inputs
            %   isFlat - true: flat scan, which looks the same in every projection.
            %
            % Outputs
            %   projections - 1-by-P string array; "all" gives every projection, or only
            %                 "planar" for a flat scan.

            arguments
                obj (1, 1)
                isFlat (1, 1) logical
            end

            projections = obj.Settings.Panorama.Projection;

            if any(projections == "all")
                projections = autopanostitch.projections.Projection.names();
                if isFlat, projections = "planar"; end
            end
        end

        function show(obj, picture, name)
            %SHOW Show a panorama in a figure, with the crop rectangle if it is used.
            %
            % Syntax
            %   obj.show(picture, name)
            %
            % Inputs
            %   picture - Panorama.
            %   name    - Projection name.

            arguments
                obj (1, 1)
                picture (:, :, 3) uint8
                name (1, 1) string
            end

            figure('Name', upper(extractBefore(name, 2)) + extractAfter(name, 1) + " panorama");
            imshow(picture);

            if obj.Settings.Output.Crop && obj.Settings.Output.ImageOutlines
                [~, box] = obj.Writer.crop(picture);
                rectangle('Position', [box(3), box(1), box(4) - box(3) + 1, box(2) - box(1) + 1], ...
                    'EdgeColor', 'r', 'LineWidth', 2, 'LineStyle', '--');
            end

            drawnow;
        end

        function cleanup = startLog(obj)
            %STARTLOG Write the command window output to log.txt in LogFolder or SaveFolder.
            %
            % Syntax
            %   cleanup = obj.startLog()
            %
            % Outputs
            %   cleanup - Object that closes the file when it is deleted; [] without a log.

            arguments
                obj (1, 1)
            end

            cleanup = [];
            folder = obj.Settings.Files.LogFolder;
            if folder == "", folder = obj.Settings.Files.SaveFolder; end
            if ~obj.Settings.Files.WriteLog || folder == "", return, end
            if ~isfolder(folder), mkdir(folder); end
            diary off % safe even if it is not on
            file = fullfile(folder, "log.txt");
            if isfile(file), delete(file); end
            diary(file);
            cleanup = onCleanup(@() diary('off'));
        end

        function startPool(obj)
            %STARTPOOL Start the workers, unless a pool is open already or this is a worker.
            %
            % Syntax
            %   obj.startPool()

            arguments
                obj (1, 1)
            end

            if ~isempty(getCurrentWorker), return, end % a worker cannot open a pool

            % Rendering and saving use the background pool. Starting it takes a few
            % seconds, so do it while the images are loaded
            parfeval(backgroundPool, @version, 0);
            if ~isempty(gcp('nocreate')), return, end

            if obj.Settings.Parallel.PoolType == "threads"
                parpool('Threads');
            else
                parpool('Processes', min(obj.Settings.Parallel.NumWorkers, parcluster('Processes').NumWorkers));
            end
        end

        function number = automaticNumber(obj)
            %AUTOMATICNUMBER Number of image sets that suits the GPUs and the free RAM.
            %
            % Syntax
            %   number = obj.automaticNumber()
            %
            % Description
            %   Two sets per GPU, or two without a GPU, but not more than fit into the
            %   free RAM with 5 GB each (2-5 GB were measured per worker).
            %
            % Outputs
            %   number - Number of sets, at least 1.

            arguments
                obj (1, 1)
            end

            number = 2 * max(1, gpuDeviceCount);
            if ~ispc, return, end % MATLAB can read the free RAM on Windows only

            [~, system] = memory;
            freeGB = system.PhysicalMemory.Available / 2 ^ 30;
            fitting = max(1, floor(freeGB / 5));

            if fitting < number
                obj.Log.add('%.0f GB of RAM are free: stitching %d image set(s) at the same time instead of %d.\n', ...
                    freeGB, fitting, number);
                number = fitting;
            end
        end
    end

    methods (Static, Access = private)
        function setCachePolicy(device, policy)
            %SETCACHEPOLICY Set how much unused memory a GPU keeps.
            %
            % Syntax
            %   Stitcher.setCachePolicy(device, policy)
            %
            % Inputs
            %   device - gpuDevice object.
            %   policy - 'minimum' | 'balanced' | 'maximum'.

            arguments
                device (1, 1)
                policy {mustBeTextScalar}
            end

            device.CachePolicy = policy;
        end

        function name = firstName(name)
            %FIRSTNAME First name of a projection, "auto" for "auto".
            %
            % Syntax
            %   name = obj.firstName(name)
            %
            % Inputs
            %   name - Projection name.
            %
            % Outputs
            %   name - Name that all projections with the same picture share.

            arguments
                name (1, 1) string
            end

            if name ~= "auto", name = autopanostitch.projections.Projection.create(name).Name; end
        end

        function text = failureText(ME, folder, number)
            %FAILURETEXT Message about an image set that failed.
            %
            % Syntax
            %   text = obj.failureText(ME, folder, number)
            %
            % Inputs
            %   ME     - Error.
            %   folder - Folder of the image set.
            %   number - Number of the set.
            %
            % Outputs
            %   text - Character vector.

            arguments
                ME (1, 1) MException
                folder (1, 1) string
                number (1, 1) double
            end

            text = sprintf('Warning: image set %d (%s) failed: %s\n\n', number, folder, ...
                getReport(ME, 'extended', 'hyperlinks', 'off'));
        end

        function [text, isFailed] = stitchOnWorker(settings, folder, number, threads)
            %STITCHONWORKER Stitch one set on a worker and collect its messages.
            %
            % Syntax
            %   [text, isFailed] = Stitcher.stitchOnWorker(settings, folder, number, threads)
            %
            % Inputs
            %   settings - Settings object.
            %   folder   - Folder of the image set.
            %   number   - Number of the set.
            %   threads  - Number of computational threads for this worker.
            %
            % Outputs
            %   text     - Command window output of the set.
            %   isFailed - true if it stopped with an error.

            arguments
                settings (1, 1) autopanostitch.Settings
                folder (1, 1) string
                number (1, 1) double
                threads (1, 1) double
            end

            settings.Parallel.MaxGPUs = 1;
            settings.Output.Show = false;

            if gpuDeviceCount > 0
                % Free unused GPU memory at once, because several workers share a GPU
                device = gpuDevice;
                policy = device.CachePolicy;
                device.CachePolicy = 'minimum';
                restorePolicy = onCleanup(@() autopanostitch.Stitcher.setCachePolicy(device, policy));
            end

            previous = maxNumCompThreads(threads); % workers start with one thread
            restore = onCleanup(@() maxNumCompThreads(previous));
            isFailed = false;

            try
                text = evalc('autopanostitch.Stitcher(settings).stitch(folder, number);');
            catch ME
                text = autopanostitch.Stitcher.failureText(ME, folder, number);
                isFailed = true;
            end
        end
    end
end

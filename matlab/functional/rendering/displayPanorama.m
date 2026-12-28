function panoramas = displayPanorama(input, images, panoramas, setNumber, setName)
    %DISPLAYPANORAMA Render, save and show the panoramas of an image set.
    %
    % Syntax
    %   displayPanorama(input, images, panoramas, setNumber, setName)
    %   panoramas = displayPanorama(...)
    %
    % Description
    %   Renders each panorama in the projections of input.panorama.projection. A
    %   picture is cropped, annotated, saved and shown right after it is rendered,
    %   and its memory is then released. Pictures are kept only if the function is
    %   called with an output argument.
    %
    % Inputs
    %   input     - Settings struct (see inputs.m). Uses panorama, gains, blending,
    %               output and parallel.maxGPUs.
    %   images    - 1-by-N struct array from loadImages. Uses image, size and, with
    %               input.panorama.fullSize, original.
    %   panoramas - Struct array from recognizePanoramas or straightening.
    %   setNumber - Number of the image set, used in the file names.
    %   setName   - Name of the image set, used in the file names.
    %
    % Outputs
    %   panoramas - The input with the field pictures: a struct with one field per
    %               projection, each with the fields panorama, annotated and cropped
    %               (RGB images, [] if not made).
    %
    % Notes
    %   - The resolution is cameras(reference).K(1,1) pixels per radian or plane unit.
    %   - If the memory is too small for a panorama, the function stops there.
    %   - When input.output.show is true, all open figures are closed before each
    %     panorama.
    %
    % See also: renderPanorama, savePanorama, imshow, figure

    arguments
        input (1, 1) struct
        images (1, :) struct
        panoramas (1, :) struct
        setNumber (1, 1) double {mustBeInteger, mustBePositive}
        setName {mustBeTextScalar}
    end

    keepPictures = nargout > 0;
    [panoramas.pictures] = deal(struct());

    for p = 1:numel(panoramas)
        if input.output.show, close all; end
        cameras = panoramas(p).cameras;
        reference = panoramas(p).reference;
        members = images(panoramas(p).images);
        pixels = {members.image};
        sizes = vertcat(members.size);

        if input.panorama.fullSize
            % Aligned on the reduced images, rendered from the original ones
            pixels = {members.original};
            originalSizes = cell2mat(cellfun(@(I) size(I, 1:3), pixels', 'UniformOutput', false));
            cameras = scaleCamerasToImages(cameras, reference, sizes, originalSizes);
            sizes = originalSizes;
        end

        opts = renderOptions(input, cameras(reference).K(1, 1), input.output.save || keepPictures);
        projections = requestedProjections(input.panorama.projection, cameras(1).isPlanar);
        motion = usedCameraMotion(input.panorama.cameraMotion, cameras);
        motionLabel = motion;
        if strcmpi(input.panorama.cameraMotion, 'auto'), motionLabel = sprintf('auto (%s)', motion); end
        fileEnd = sprintf('_%s_%d_%d_%s', motion, setNumber, panoramas(p).number, setName);

        drawn = struct(); % base projection -> name that its picture is stored under
        files = struct(); % name -> files with its picture

        for k = 1:numel(projections)
            projection = projections(k);
            fprintf('\nPanorama %d | Camera motion: %s | Projection %d of %d: %s\n', ...
                panoramas(p).number, motionLabel, k, numel(projections), projection);

            % Second names, such as 'equirectangular' for 'spherical', give the same
            % picture. A planar panorama of 180 deg or more was drawn as cylindrical
            base = baseProjection(projection);

            if isfield(drawn, base)
                source = drawn.(base);
                fprintf('Same picture as %s\n', source);

                if strcmp(baseProjection(source), base) && projection ~= source
                    copyPictures(files.(source), source, projection);
                    if keepPictures, panoramas(p).pictures.(projection) = panoramas(p).pictures.(source); end
                end

                continue
            end

            % The projection can change: "auto" is replaced by the chosen one, and
            % planar becomes cylindrical at 180 deg or more
            [panorama, annotated, projection] = renderPanorama(pixels, sizes, cameras, projection, reference, opts);

            if isempty(panorama)
                warning('displayPanorama:Skipped', ...
                    'Panorama skipped due to insufficient memory for %s frame.', projection);
                return
            end

            projection = string(projection);
            drawn.(base) = projection;
            drawn.(baseProjection(projection)) = projection;
            [files.(projection), cropped] = savePanorama(input, panorama, annotated, projection, fileEnd);

            if input.output.show
                name = char(projection);
                figure('Name', [upper(name(1)), name(2:end), ' panorama']);
                imshow(panorama);
                drawnow;
            end

            if keepPictures
                panoramas(p).pictures.(projection) = struct('panorama', panorama, ...
                    'annotated', annotated, 'cropped', cropped);
            end

            clear panorama annotated cropped % before the next one is rendered
        end

        fprintf('\n');
    end

end

function opts = renderOptions(input, resolution, annotate)
    %RENDEROPTIONS Options of renderPanorama from the settings.
    %
    % Syntax
    %   opts = renderOptions(input, resolution, annotate)
    %
    % Inputs
    %   input      - Settings struct (see inputs.m).
    %   resolution - Pixels per radian or plane unit.
    %   annotate   - false: no annotated copy, because nobody uses it.
    %
    % Outputs
    %   opts - Options struct for renderPanorama.

    arguments
        input (1, 1) struct
        resolution (1, 1) double {mustBePositive}
        annotate (1, 1) logical
    end

    panorama = input.panorama; gains = input.gains; blending = input.blending;

    opts = struct('fPan', resolution, 'anglePower', 2, 'cropBorder', true, ...
        'panoramaScale', panorama.scale, ...
        'maxPanoramaWidth', panorama.maxWidth, ...
        'maxPanoramaHeight', panorama.maxHeight, ...
        'canvasColor', panorama.canvasColor, ...
        'planarView', panorama.planarView, ...
        'planarWideAction', panorama.planarWideAction, ...
        'gainCompensation', gains.enabled, ...
        'sigmaN', gains.sigmaN, ...
        'sigmag', gains.sigmaG, ...
        'blockGains', gains.perBlock, ...
        'blending', blending.method, ...
        'seamFinder', blending.seamFinder, ...
        'seamBands', blending.seamBands, ...
        'seamBase', blending.seamBase, ...
        'pyrLevels', blending.bands, ...
        'pyrSigma', blending.sigma, ...
        'maxGPUs', input.parallel.maxGPUs, ...
        'showPanoramaImgsNums', annotate && input.output.imageNumbers, ...
        'showCropBoundingBox', annotate && input.output.imageOutlines);

    % Planar canvas height: keep the full panorama or use the default crop
    if panorama.planarFullHeight, opts.planarVertStretch = Inf; end
end

function copyPictures(files, source, projection)
    %COPYPICTURES Save the files of a picture under a second projection name.
    %
    % Syntax
    %   copyPictures(files, source, projection)
    %
    % Inputs
    %   files      - Files of the picture (string array, may be empty).
    %   source     - Projection name at the start of their names.
    %   projection - Projection name of the copies.

    arguments
        files (1, :) string
        source (1, 1) string
        projection (1, 1) string
    end

    for file = files
        [folder, name, extension] = fileparts(file);
        copyfile(file, fullfile(folder, projection + extractAfter(name, strlength(source)) + extension));
    end

end

function projections = requestedProjections(value, isFlat)
    %REQUESTEDPROJECTIONS Projections to render for input.panorama.projection.
    %
    % Syntax
    %   projections = requestedProjections(value, isFlat)
    %
    % Inputs
    %   value  - Names from projectionNames, "auto" or "all"; string array,
    %            character vector or cell array.
    %   isFlat - true: flat scan, which looks the same in every projection.
    %
    % Outputs
    %   projections - 1-by-P string array; "all" gives every projection, or only
    %                 "planar" for a flat scan.

    arguments
        value {mustBeText}
        isFlat (1, 1) logical
    end

    names = projectionNames();
    projections = reshape(string(value), 1, []);

    for k = 1:numel(projections)
        projections(k) = validatestring(projections(k), [names, "auto", "all"], ...
            'displayPanorama', 'input.panorama.projection');
    end

    if any(projections == "all")
        projections = names;
        if isFlat, projections = "planar"; end
    end

end

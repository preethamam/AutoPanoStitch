function panoramas = stitchImageSet(input, folder, number)
    %STITCHIMAGESET Stitch the panoramas of one image set.
    %
    % Syntax
    %   stitchImageSet(input, folder, number)
    %   panoramas = stitchImageSet(...)
    %
    % Description
    %   Runs the whole pipeline: features, matching, image matching, bundle
    %   adjustment, straightening, rendering and saving. Data that later stages do
    %   not need is released on the way.
    %
    % Inputs
    %   input  - Settings struct (see inputs.m).
    %   folder - Folder with the images of the set. Its name is used in the names of
    %            the saved files.
    %   number - Number of the set, used in the names of the saved files.
    %
    % Outputs
    %   panoramas - 1-by-P struct array with the fields number, images, cameras,
    %               reference (see recognizePanoramas) and pictures (see
    %               displayPanorama). Ask for it only if you need the pictures,
    %               because they stay in memory.
    %
    % See also: main, stitchImageSets, loadImages, imageMatching, recognizePanoramas

    arguments
        input (1, 1) struct
        folder {mustBeTextScalar, mustBeFolder}
        number (1, 1) double {mustBeInteger, mustBePositive}
    end

    total = tic;
    [~, name, extension] = fileparts(folder);
    name = [char(name), char(extension)]; % a folder name can contain a dot
    fprintf('Image number: %i | Current folder: %s\n', number, name);
    fprintf('Camera motion: %s | Panorama projection: %s\n', input.panorama.cameraMotion, ...
        strjoin(string(input.panorama.projection), ', '));

    %% Load images and extract features
    stage = tic;
    images = loadImages(input, folder);
    fprintf('Loaded %d images (+ features): %f seconds\n', numel(images), toc(stage));

    %% Match features
    stage = tic;

    if input.matching.pairwise
        pairs = featureMatchingPairwise(input, images);
    else
        pairs = featureMatchingGlobal(input, images);
    end

    images = rmfield(images, 'descriptors');
    fprintf('Matched features: %f seconds\n', toc(stage));

    %% Find the image pairs that belong together
    stage = tic;
    [links, components] = imageMatching(input, images, pairs);
    clear pairs
    fprintf('Matched images: %f seconds\n', toc(stage));

    %% Recognize panoramas and perform bundle adjustment
    stage = tic;
    panoramas = recognizePanoramas(input, images, links, components);
    fprintf('Recognized panoramas and performed bundle adjustment: %f seconds\n', toc(stage));

    %% Straighten panoramas
    stage = tic;
    panoramas = straightening(input, panoramas);
    fprintf('Automatic panorama straightening: %f seconds\n', toc(stage));

    %% Render, crop, save and display panoramas
    stage = tic;
    reportGPUMemory(sprintf('Before dataset %d', number));

    if nargout > 0
        panoramas = displayPanorama(input, images, panoramas, number, name);
    else
        displayPanorama(input, images, panoramas, number, name);
    end

    reportGPUMemory(sprintf('After dataset %d', number));
    fprintf('Rendering, saving and display time: %f seconds\n', toc(stage));

    fprintf('----------------------------------------------------------------------------------------\n');
    fprintf('Total runtime (stitching): %f seconds\n', toc(total));
    fprintf('----------------------------------------------------------------------------------------\n\n');
end

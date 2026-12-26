function panoramas = recognizePanoramas(input, images, links, components)
    %RECOGNIZEPANORAMAS Run bundle adjustment on each panorama of an image set.
    %
    % Syntax
    %   panoramas = recognizePanoramas(input, images, links, components)
    %
    % Description
    %   Each connected component of the match graph is one panorama. For every
    %   component with more than one image, this function selects the links of its
    %   images and refines the cameras with bundleAdjustmentRKfFast. Images without
    %   links are skipped. Large enough panoramas are adjusted at the same time.
    %
    % Inputs
    %   input      - Settings struct (see inputs.m). Uses adjustment and
    %                panorama.cameraMotion.
    %   images     - 1-by-N struct array from loadImages. Uses size and keypoints.
    %   links      - Struct array of matched image pairs from imageMatching.
    %   components - 1-by-N connected component label of each image.
    %
    % Outputs
    %   panoramas - 1-by-P struct array with the fields
    %                 number    - component label, used in the file names
    %                 images    - indices of its images
    %                 cameras   - camera struct array (see bundleAdjustmentRKfFast)
    %                 reference - reference image, as an index into cameras.
    %
    % See also: imageMatching, bundleAdjustmentRKfFast, straightening

    arguments
        input (1, 1) struct
        images (1, :) struct
        links (1, :) struct
        components (1, :) double {mustBeInteger, mustBePositive}
    end

    minParallel = 10; % images outside the largest panorama that outweigh sending the data
    if isempty(links), warning('No images matched.'), end
    fprintf('Found %i panorama images set(s).\n', max(components));
    panoramas = struct('number', {}, 'images', {}, 'cameras', {}, 'reference', {});

    numbers = 1:max(components);
    members = arrayfun(@(number) find(components == number), numbers, 'UniformOutput', false);
    single = cellfun(@isscalar, members);

    for k = find(single)
        warning('Skipping bundle adjustment as only one image found');
    end

    numbers = numbers(~single); members = members(~single);
    count = numel(numbers);
    if count == 0, return, end

    % Data of each panorama, with link indices into its members
    jobs = struct('links', cell(1, count), 'keypoints', [], 'sizes', []);

    for k = 1:count
        own = links(components([links.i]) == numbers(k));
        [~, i] = ismember([own.i], members{k}); i = num2cell(i); [own.i] = i{:};
        [~, j] = ismember([own.j], members{k}); j = num2cell(j); [own.j] = j{:};
        jobs(k).links = own;
        jobs(k).keypoints = {images(members{k}).keypoints};
        jobs(k).sizes = vertcat(images(members{k}).size);
    end

    % Several panoramas at the same time, if they are large enough to gain from it
    cameras = cell(1, count); reference = cell(1, count); text = cell(1, count);
    sizes = sort(cellfun(@numel, members), 'descend');

    if count > 1 && sum(sizes(2:end)) >= minParallel

        parfor k = 1:count
            [text{k}, cameras{k}, reference{k}] = adjustOnWorker(input, jobs(k));
        end

        fprintf('%s', text{:});
    else

        for k = 1:count
            [cameras{k}, reference{k}] = adjustPanorama(input, jobs(k));
        end

    end

    panoramas = struct('number', num2cell(numbers), 'images', members, 'cameras', cameras, 'reference', reference);
end

%--------------------------------------------------------------------------------------------------------
% Auxiliary functions
%--------------------------------------------------------------------------------------------------------
function [cameras, reference] = adjustPanorama(input, job)
    %ADJUSTPANORAMA Bundle adjustment of one panorama.
    %
    % Syntax
    %   [cameras, reference] = adjustPanorama(input, job)
    %
    % Inputs
    %   input - Settings struct.
    %   job   - Struct with the fields links, keypoints and sizes of the panorama.
    %
    % Outputs
    %   cameras   - Camera struct array.
    %   reference - Reference image, as an index into cameras.

    arguments
        input (1, 1) struct
        job (1, 1) struct
    end

    adjustTimer = tic;
    [cameras, reference] = bundleAdjustmentRKfFast(input, job.links, job.keypoints, job.sizes);
    fprintf('Final alignment (Bundle adjustment): %f seconds\n', toc(adjustTimer));
end

function [text, cameras, reference] = adjustOnWorker(input, job)
    %ADJUSTONWORKER Run adjustPanorama on a worker and collect its messages.
    %
    % Syntax
    %   [text, cameras, reference] = adjustOnWorker(input, job)
    %
    % Inputs
    %   input, job - See adjustPanorama.
    %
    % Outputs
    %   text               - Command window output.
    %   cameras, reference - See adjustPanorama.

    arguments
        input (1, 1) struct %#ok<INUSA> used by evalc
        job (1, 1) struct %#ok<INUSA>
    end

    [text, cameras, reference] = evalc('adjustPanorama(input, job)');
end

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
    %   links are skipped.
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
    %                 reference - reference image, as an index into cameras
    %
    % See also: imageMatching, bundleAdjustmentRKfFast, straightening

    arguments
        input (1, 1) struct
        images (1, :) struct
        links (1, :) struct
        components (1, :) double {mustBeInteger, mustBePositive}
    end

    if isempty(links), warning('No images matched.'), end
    fprintf('Found %i panorama images set(s).\n', max(components));
    panoramas = struct('number', {}, 'images', {}, 'cameras', {}, 'reference', {});

    for number = 1:max(components)
        members = find(components == number);

        if isscalar(members)
            warning('Skipping bundle adjustment as only one image found');
            continue
        end

        % Links of these images, with indices into members
        own = links(components([links.i]) == number);
        [~, i] = ismember([own.i], members); i = num2cell(i); [own.i] = i{:};
        [~, j] = ismember([own.j], members); j = num2cell(j); [own.j] = j{:};

        adjustTimer = tic;
        [cameras, reference] = bundleAdjustmentRKfFast(input, own, {images(members).keypoints}, ...
            vertcat(images(members).size));
        fprintf('Final alignment (Bundle adjustment): %f seconds\n', toc(adjustTimer));

        panoramas(end + 1) = struct('number', number, 'images', members, ...
            'cameras', cameras, 'reference', reference); %#ok<AGROW>
    end

end

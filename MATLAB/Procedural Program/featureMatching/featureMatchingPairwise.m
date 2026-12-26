function pairs = featureMatchingPairwise(input, images)
    %FEATUREMATCHINGPAIRWISE Match the features of every image pair in parallel.
    %
    % Syntax
    %   pairs = featureMatchingPairwise(input, images)
    %
    % Description
    %   Matches all pairs on the GPUs (matchFeaturesGPU), or each pair with MATLAB's
    %   matchFeatures or matchFeaturesScratch on the CPU. There, on
    %   a process pool, the workers read the descriptors of their two images from a
    %   shared temporary file instead of receiving a copy of all descriptors.
    %
    % Inputs
    %   input  - Settings struct (see inputs.m). Uses parallel.maxGPUs and
    %            input.matching: useMATLAB, useGPU, method, threshold,
    %            maxRatio, and nearestNeighbor for matchFeaturesScratch.
    %   images - 1-by-N struct array from loadImages. Uses descriptors.
    %
    % Outputs
    %   pairs - 1-by-N*(N-1)/2 struct array with the fields
    %             i, j    - image indices, i < j
    %             matches - K-by-2 matched feature indices [index_i index_j].
    %
    % See also: featureMatchingGlobal, matchFeaturesGPU, matchFeatures, matchFeaturesScratch

    arguments
        input (1, 1) struct
        images (1, :) struct
    end

    N = numel(images);
    [i, j] = find(triu(true(N), 1));
    options = input.matching;

    if useGPU(options, images)

        try
            matches = matchFeaturesGPU({images.descriptors}, i(:)', j(:)', 'MatchThreshold', options.threshold, ...
                'MaxRatio', options.maxRatio, 'MaxGPUs', input.parallel.maxGPUs);
            pairs = struct('i', num2cell(i(:)'), 'j', num2cell(j(:)'), 'matches', matches);
            return
        catch ME
            if ~isMemoryError(ME), rethrow(ME); end
            warning('featureMatchingPairwise:GPUMemory', 'Not enough free GPU memory; matching on the CPU instead.');
        end

    end

    matches = cell(1, numel(i));
    [source, removeFile] = shareDescriptors({images.descriptors}); %#ok<ASGLU>

    parfor p = 1:numel(i)
        matches{p} = matchPair(options, readDescriptors(source, i(p)), readDescriptors(source, j(p)));
    end

    pairs = struct('i', num2cell(i(:)'), 'j', num2cell(j(:)'), 'matches', matches);
end

%--------------------------------------------------------------------------------------------------------
% Auxiliary functions
%--------------------------------------------------------------------------------------------------------
function tf = useGPU(options, images)
    %USEGPU Can the image pairs be matched on the GPU?
    %
    % Syntax
    %   tf = useGPU(options, images)
    %
    % Inputs
    %   options - Struct input.matching.
    %   images  - 1-by-N struct array with the field descriptors.
    %
    % Outputs
    %   tf - false without a GPU, with matchFeaturesScratch or binary features.

    arguments
        options (1, 1) struct
        images (1, :) struct
    end

    tf = options.useGPU && options.useMATLAB && gpuDeviceCount > 0 && ...
        all(cellfun(@isnumeric, {images.descriptors}));
end

function [source, removeFile] = shareDescriptors(descriptors)
    %SHAREDESCRIPTORS Put the descriptors where all workers can read them.
    %
    % Syntax
    %   [source, removeFile] = shareDescriptors(descriptors)
    %
    % Inputs
    %   descriptors - 1-by-N cell array, one descriptor set per image.
    %
    % Outputs
    %   source     - Struct for readDescriptors. The field file names the shared
    %                file; it is empty if the descriptors are passed on in the field
    %                sets (no process pool, binary features, or little data).
    %   removeFile - OnCleanup object that deletes the file, [] without a file.

    arguments
        descriptors (1, :) cell
    end

    minBytes = 2e7; % sending less than this is as fast
    source = struct('file', '', 'sets', {descriptors}, 'sizes', [], 'offsets', [], 'type', '');
    removeFile = [];
    type = class(descriptors{1});
    if ~ismember(type, {'single', 'double'}) || ~isa(gcp('nocreate'), 'parallel.ProcessPool'), return, end

    sizes = cell2mat(cellfun(@(d) size(d), descriptors', 'UniformOutput', false));
    bytes = prod(sizes, 2) * (4 + 4 * strcmp(type, 'double'));
    if sum(bytes) < minBytes || ~all(cellfun(@(d) isa(d, type), descriptors)), return, end

    file = [tempname, '.bin'];
    id = fopen(file, 'w');
    if id < 0, return, end
    removeFile = onCleanup(@() delete(file));
    written = cellfun(@(d) fwrite(id, d, type), descriptors);
    fclose(id);
    if sum(written) ~= sum(prod(sizes, 2)), return, end % disk full

    source = struct('file', file, 'sets', {{}}, 'sizes', sizes, 'offsets', [0; cumsum(bytes(1:end - 1))], 'type', type);
end

function descriptors = readDescriptors(source, i)
    %READDESCRIPTORS Descriptors of one image.
    %
    % Syntax
    %   descriptors = readDescriptors(source, i)
    %
    % Inputs
    %   source - Struct from shareDescriptors.
    %   i      - Image index.
    %
    % Outputs
    %   descriptors - Descriptor matrix or binaryFeatures object.

    arguments
        source (1, 1) struct
        i (1, 1) double {mustBeInteger, mustBePositive}
    end

    if isempty(source.file)
        descriptors = source.sets{i};
        return
    end

    id = fopen(source.file, 'r');
    if id < 0, error('featureMatchingPairwise:File', 'Cannot read %s.', source.file); end
    closeFile = onCleanup(@() fclose(id));
    fseek(id, source.offsets(i), 'bof');
    descriptors = fread(id, source.sizes(i, :), ['*', source.type]);
end

function matches = matchPair(options, features1, features2)
    %MATCHPAIR Match the descriptors of two images, one to one.
    %
    % Syntax
    %   matches = matchPair(options, features1, features2)
    %
    % Inputs
    %   options   - Struct input.matching.
    %   features1 - Descriptors of image i.
    %   features2 - Descriptors of image j.
    %
    % Outputs
    %   matches - K-by-2 matched descriptor indices [index_i index_j].
    %
    % Notes
    %   MaxRatio applies Lowe's ratio test in both matchers.

    arguments
        options (1, 1) struct
        features1 {mustBeA(features1, {'numeric', 'logical', 'binaryFeatures'})}
        features2 {mustBeA(features2, {'numeric', 'logical', 'binaryFeatures'})}
    end

    common = {'Method', options.method, 'MatchThreshold', options.threshold, ...
        'MaxRatio', options.maxRatio, 'Unique', true};

    if options.useMATLAB
        matches = matchFeatures(features1, features2, common{:});
    else
        matches = matchFeaturesScratch(features1, features2, common{:}, ...
            'ApproxFloatNNMethod', options.nearestNeighbor, 'ApproxKDBucketSize', 40);
    end

    matches = double(matches);
end

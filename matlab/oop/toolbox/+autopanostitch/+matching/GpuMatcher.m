classdef GpuMatcher < autopanostitch.matching.FeatureMatcher
    %GPUMATCHER Exact pairwise matching on one or several GPUs.
    %
    % Syntax
    %   matcher = autopanostitch.matching.GpuMatcher(settings, maxGPUs, fallback)
    %
    % Description
    %   Gives the matches of matchFeatures with the method "Exhaustive". Binary
    %   features, and images that don't fit into the GPU memory, are matched by the
    %   fallback on the CPU.
    %
    % Inputs
    %   settings - Settings group Matching; uses Threshold and MaxRatio.
    %   maxGPUs  - Largest number of GPUs.
    %   fallback - FeatureMatcher object for the CPU.
    %
    % See also: autopanostitch.matching.FeatureMatcher

    properties (SetAccess = immutable)
        Settings (1, 1) autopanostitch.settings.Matching
        MaxGPUs (1, 1) double = Inf
        Fallback
    end

    properties
        % Descriptor distances computed at once, []: from the free GPU memory
        PartSize double {mustBeScalarOrEmpty, mustBePositive} = []
    end

    properties (Access = private)
        % Distances of this session, which decide when the other GPUs start
        TotalWork (1, 1) double = 0
    end

    methods
        function obj = GpuMatcher(settings, maxGPUs, fallback)
            arguments
                settings (1, 1) autopanostitch.settings.Matching = autopanostitch.settings.Matching()
                maxGPUs (1, 1) double {mustBePositive} = Inf
                fallback (1, 1) autopanostitch.matching.FeatureMatcher = autopanostitch.matching.LibraryMatcher(settings)
            end

            obj.Settings = settings;
            obj.MaxGPUs = maxGPUs;
            obj.Fallback = fallback;
        end

        function pairs = match(obj, images)
            %MATCH Match all pairs of images, see FeatureMatcher.
            %
            % Syntax
            %   pairs = obj.match(images)
            %
            % Inputs
            %   images - 1-by-N Image array.
            %
            % Outputs
            %   pairs - 1-by-P ImagePair array.

            arguments
                obj (1, 1)
                images (1, :) autopanostitch.images.Image
            end

            descriptors = {images.Descriptors};

            if all(cellfun(@isnumeric, descriptors))
                [i, j] = autopanostitch.matching.ImagePair.allPairs(numel(images));

                try
                    pairs = autopanostitch.matching.ImagePair.fromLists(i, j, obj.matchDescriptors(descriptors, i, j));
                    return
                catch ME
                    if ~autopanostitch.utils.Gpu.isMemoryError(ME), rethrow(ME); end
                    warning('autopanostitch:GpuMatcher:Memory', ...
                        'Not enough free GPU memory; matching on the CPU instead.');
                end
            end

            pairs = obj.Fallback.match(images);
        end

        function matches = matchDescriptors(obj, descriptors, i, j)
            %MATCHDESCRIPTORS Match the descriptors of image pairs on the GPUs.
            %
            % Syntax
            %   matches = obj.matchDescriptors(descriptors, i, j)
            %
            % Inputs
            %   descriptors - 1-by-N cell array of K-by-D matrices.
            %   i, j        - 1-by-P image indices of the pairs.
            %
            % Outputs
            %   matches - 1-by-P cell array of M-by-2 feature indices.

            arguments
                obj (1, 1)
                descriptors (1, :) cell
                i (1, :) double {mustBeInteger, mustBePositive}
                j (1, :) double {mustBeInteger, mustBePositive}
            end

            matches = cell(1, numel(i));
            if isempty(i), return, end
            options = struct('MatchThreshold', obj.Settings.Threshold, 'MaxRatio', obj.Settings.MaxRatio, ...
                'PartSize', obj.PartSize);
            count = cellfun(@(d) size(d, 1), descriptors);
            work = count(i) .* count(j); % distances of each pair

            current = gpuDevice().Index;
            others = setdiff(1:gpuDeviceCount, current);
            numGPUs = max(1, min([obj.MaxGPUs, numel(others) + 1, floor(sum(work) / 1.5e9)]));

            % The first use of the other GPUs in a session takes about 11 s, as long as
            % 6e10 distances on one GPU. They are started once this much work has come up,
            % so a single image set does not wait for them, and a long run waits once.
            obj.TotalWork = obj.TotalWork + sum(work);
            if obj.TotalWork < 6e10, numGPUs = 1; end

            devices = [current, others(1:numGPUs - 1)];
            share = min(numGPUs, 1 + floor((cumsum(work) - work / 2) / max(1, sum(work)) * numGPUs));

            % Threads of the background pool see the descriptors without copying them
            jobs = cell(1, numGPUs);
            run = @autopanostitch.matching.GpuMatcher.matchOnDevice;

            for d = 2:numGPUs
                jobs{d} = parfeval(backgroundPool, run, 1, descriptors, i(share == d), j(share == d), devices(d), options);
            end

            matches(share == 1) = run(descriptors, i(share == 1), j(share == 1), current, options);

            for d = 2:numGPUs

                try
                    matches(share == d) = fetchOutputs(jobs{d});
                catch ME
                    warning('autopanostitch:GpuMatcher:Worker', ...
                        'A parallel worker failed (%s); its pairs are matched again.', ME.message);
                    matches(share == d) = run(descriptors, i(share == d), j(share == d), current, options);
                end
            end
        end
    end

    methods (Static)
        function matches = matchOnDevice(descriptors, i, j, device, options)
            %MATCHONDEVICE Match some pairs on one GPU.
            %
            % Syntax
            %   matches = obj.matchOnDevice(descriptors, i, j, device, options)
            %
            % Inputs
            %   descriptors - 1-by-N cell array of M-by-D descriptors.
            %   i, j        - 1-by-P image indices.
            %   device      - GPU index.
            %   options     - Options of matchFeaturesGPU.
            %
            % Outputs
            %   matches - 1-by-P cell array of K-by-2 indices.

            arguments
                descriptors (1, :) cell
                i (1, :) double
                j (1, :) double
                device (1, 1) double
                options (1, 1) struct
            end

            g = gpuDevice;
            if g.Index ~= device, g = gpuDevice(device); end
            free = double(g.AvailableMemory);
            partSize = options.PartSize;
            if isempty(partSize), partSize = max(1e6, 0.4 * free / 4); end % single: 4 bytes
            budget = 0.3 * free;                            % bytes for descriptors kept on the GPU
            kept = cell(size(descriptors)); used = 0;
            matches = cell(1, numel(i));

            for p = 1:numel(i)

                for image = [i(p), j(p)]

                    if isempty(kept{image})
                        bytes = 4 * numel(descriptors{image});

                        if used + bytes > budget
                            kept([1:min(i(p), j(p)) - 1, min(i(p), j(p)) + 1:max(i(p), j(p)) - 1, max(i(p), j(p)) + 1:end]) = {[]};
                            used = 4 * sum(cellfun(@numel, kept));
                        end

                        x = gpuArray(single(descriptors{image}))';
                        kept{image} = x ./ max(vecnorm(x), eps('single'));
                        used = used + bytes;
                    end

                end

                matches{p} = autopanostitch.matching.GpuMatcher.matchPairOnGPU(kept{i(p)}, kept{j(p)}, options.MatchThreshold, options.MaxRatio, partSize);
            end

        end
    end

    methods (Static, Access = private)
        function matches = matchPairOnGPU(x, y, threshold, maxRatio, partSize)
            %MATCHPAIRONGPU Mutual nearest neighbors of two descriptor sets.
            %
            % Syntax
            %   matches = obj.matchPairOnGPU(x, y, threshold, maxRatio, partSize)
            %
            % Description
            %   For unit vectors, the squared distance is 2 - 2 * dot product.
            %
            % Inputs
            %   x, y      - D-by-M gpuArrays of unit column vectors.
            %   threshold - Largest distance in percent of the largest possible one, 4.
            %   maxRatio  - Largest ratio of the best and second best distance.
            %   partSize  - Largest number of dot products computed at once.
            %
            % Outputs
            %   matches - K-by-2 indices [index_x index_y], sorted by index_x.

            arguments
                x (:, :) gpuArray                           % (single would move the data to the CPU)
                y (:, :) gpuArray
                threshold (1, 1) double
                maxRatio (1, 1) double
                partSize (1, 1) double
            end

            nx = size(x, 2); ny = size(y, 2);
            matches = zeros(0, 2);
            if nx == 0 || ny == 0, return, end

            % Nearest neighbors in both directions
            step = max(1, floor(partSize / ny));

            if step >= nx
                dots = x' * y;
                [best, toY] = max(dots, [], 2);
                [~, toX] = max(dots, [], 1);
            else
                best = zeros(nx, 1, 'like', x); toY = best;
                bestX = -inf(1, ny, 'like', x); toX = zeros(1, ny, 'like', x);

                for first = 1:step:nx
                    rows = first:min(nx, first + step - 1);
                    dots = x(:, rows)' * y;
                    [best(rows), toY(rows)] = max(dots, [], 2);
                    [value, row] = max(dots, [], 1);
                    better = value > bestX;
                    toX(better) = row(better) + first - 1;
                    bestX = max(bestX, value);
                end

            end

            index = (1:nx)';
            limit = 4 * threshold / 100;
            keep = gather(find(max(2 - 2 * best, 0) <= limit & reshape(toX(toY), [], 1) == index));
            if isempty(keep), return, end
            partner = toY(keep);

            % Ratio test, only for the remaining features
            if maxRatio < 1 && ny > 1
                passed = false(numel(keep), 1);

                for first = 1:step:numel(keep)
                    part = (first:min(numel(keep), first + step - 1))';
                    dots = x(:, keep(part))' * y;
                    at = double(part - first + 1) + (double(partner(part)) - 1) * numel(part);
                    nearest = max(2 - 2 * dots(at), 0);
                    dots(at) = -Inf;
                    second = max(2 - 2 * max(dots, [], 2), 0);
                    passed(part) = gather(second >= 1e-6 & nearest <= maxRatio * second);
                end

                keep = keep(passed); partner = partner(passed);
                if isempty(keep), return, end               % keeps matches K-by-2
            end

            matches = [double(keep), double(gather(partner))];
        end
    end
end

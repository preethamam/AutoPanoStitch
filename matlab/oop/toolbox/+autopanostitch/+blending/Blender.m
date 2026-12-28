classdef (Abstract) Blender
    %BLENDER Combines the warped images into the panorama.
    %
    % Syntax
    %   blender = autopanostitch.blending.Blender.create(options)
    %   [panorama, limits] = blender.blend(images, canvas, coverage, gains)
    %
    % Description
    %   Works in tiles, on one or several GPUs or on the threads of the CPU. The tile
    %   size and the number of GPUs don't change the panorama. Subclasses blend the
    %   pixels of a tile.
    %
    % See also: autopanostitch.rendering.Canvas, autopanostitch.blending.SeamFinder, autopanostitch.blending.GainCompensator

    properties (SetAccess = protected)
        Options (1, 1) autopanostitch.rendering.RenderOptions
        % GPU memory for a tile in bytes per pixel
        BytesPerPixel (1, 1) double = 80
    end

    methods (Abstract, Access = protected)
        % Blend the pixels of a tile.
        %
        % Inputs
        %   plan      - Struct, see prepare
        %   rowLimits - [first last] canvas row of the tile
        %   colLimits - [first last] canvas column of the tile
        %   like      - Prototype that sets the class and the device
        %
        % Outputs
        %   rgb     - H-by-W-by-3 colors in [0,1]
        %   covered - H-by-W logical, true where an image covers the pixel
        [rgb, covered] = blendColors(obj, plan, rowLimits, colLimits, like)
    end

    methods
        function [panorama, limits] = blend(obj, images, canvas, coverage, gains)
            %BLEND Blend all images.
            %
            % Syntax
            %   [panorama, limits] = obj.blend(images, canvas, coverage, gains)
            %
            % Inputs
            %   images   - 1-by-N cell array of images.
            %   canvas   - Canvas object.
            %   coverage - Coverage object of the canvas.
            %   gains    - N-by-3 gains per image and color channel.
            %
            % Outputs
            %   panorama - H-by-W-by-3 uint8 image.
            %   limits   - [firstRow lastRow firstCol lastCol] of the covered pixels, []
            %              if there are none.

            arguments
                obj (1, 1)
                images cell
                canvas (1, 1) autopanostitch.rendering.Canvas
                coverage (1, 1) autopanostitch.blending.Coverage
                gains (:, 3) {mustBeNumeric}
            end

            H = canvas.Size(1); W = canvas.Size(2);
            background = 255 * uint8(obj.Options.Panorama.CanvasColor == "white");
            panorama = repmat(background, H, W, 3);
            limits = [];
            plan = struct('images', {images}, 'canvas', canvas, 'coverage', coverage, 'gains', single(gains), ...
                'seams', [], 'bands', 1, 'sigma', 0, 'margin', 0, 'unit', 1, 'background', background, ...
                'useGPU', obj.Options.UseGPU && autopanostitch.utils.Gpu.isAvailable());
            plan = obj.prepare(plan);

            % ---- Tiles, shared between the devices (0: CPU thread) ----
            [tiles, work] = obj.planTiles(plan);
            if isempty(tiles), return, end
            devices = obj.chooseDevices(plan, sum(work), size(tiles, 1));
            share = min(numel(devices), 1 + floor((cumsum(work) - work / 2) / sum(work) * numel(devices)));
            jobs = cell(1, numel(devices));

            % Threads of the background pool see the images without copying them
            for d = 2:numel(devices)
                jobs{d} = parfeval(backgroundPool, @blendTiles, 1, obj, plan, tiles(share == d, :), devices(d));
            end

            for d = 1:numel(devices)
                mine = tiles(share == d, :);

                if d == 1
                    results = obj.blendTiles(plan, mine, devices(1));
                else

                    try
                        results = fetchOutputs(jobs{d});
                    catch ME
                        warning('autopanostitch:Blender:Worker', ...
                            'A parallel worker failed (%s); its tiles are blended again.', ME.message);
                        results = obj.blendTiles(plan, mine, devices(1));
                    end
                end

                for t = 1:numel(results)
                    panorama(mine(t, 1):mine(t, 2), mine(t, 3):mine(t, 4), :) = results(t).tile;
                    results(t).tile = [];
                    limits = obj.joinLimits(limits, results(t).limits);
                end
            end
        end

        function results = blendTiles(obj, plan, tiles, device)
            %BLENDTILES Blend some tiles on one GPU or CPU thread.
            %
            % Syntax
            %   results = obj.blendTiles(plan, tiles, device)
            %
            % Inputs
            %   plan   - Struct of blendPanorama.
            %   tiles  - T-by-4 [firstRow lastRow firstCol lastCol].
            %   device - GPU index | 0: CPU.
            %
            % Outputs
            %   results - T-by-1 struct array with the outputs tile and limits of blendTile.

            arguments
                obj (1, 1)
                plan (1, 1) struct
                tiles (:, 4) double
                device (1, 1) double
            end

            results = repmat(struct('tile', [], 'limits', []), size(tiles, 1), 1);
            budget = 0; % bytes for images kept on the GPU
            source = plan.images;

            if device > 0
                g = gpuDevice;
                if g.Index ~= device, g = gpuDevice(device); end
                budget = 0.15 * double(g.AvailableMemory);
                if ~isempty(plan.seams), plan.seams.labels = gpuArray(plan.seams.labels); end
            end

            margin = plan.margin;

            for t = 1:size(tiles, 1)

                if budget > 0
                    % Keep the images on the GPU as long as neighboring tiles need them
                    H = plan.canvas.Size(1); W = plan.canvas.Size(2);
                    boxes = plan.coverage.boxes([max(1, tiles(t, 1) - 2 * margin), min(H, tiles(t, 2) + 2 * margin)], ...
                        [max(1, tiles(t, 3) - 2 * margin), min(W, tiles(t, 4) + 2 * margin)]);
                    plan.images = obj.keepOnGPU(plan.images, source, boxes(:, 1) > 0, budget);
                end

                [results(t).tile, results(t).limits] = obj.blendOrSplit(plan, source, tiles(t, 1:2), tiles(t, 3:4));
            end

        end
    end

    methods (Static)
        function blender = create(options)
            %CREATE Blender chosen by the setting Blending.Method.
            %
            % Syntax
            %   blender = Blender.create(options)
            %
            % Inputs
            %   options - RenderOptions object.
            %
            % Outputs
            %   blender - Object of a subclass.

            arguments
                options (1, 1) autopanostitch.rendering.RenderOptions
            end

            switch options.Blending.Method
                case "multiband", blender = autopanostitch.blending.MultibandBlender(options);
                case "linear", blender = autopanostitch.blending.LinearBlender(options);
                case "none", blender = autopanostitch.blending.OverlayBlender(options);
            end
        end
    end

    methods (Access = protected)
        function plan = prepare(~, plan)
            %PREPARE Data that all tiles share; nothing by default.
            %
            % Syntax
            %   plan = obj.prepare(plan)
            %
            % Inputs
            %   plan - Struct with the fields images, canvas, coverage, gains, seams, bands,
            %          sigma, margin (pixels a tile needs around it), unit (tiles start on
            %          multiples of it), background and useGPU.
            %
            % Outputs
            %   plan - Completed struct.

            arguments
                ~
                plan (1, 1) struct
            end
        end

        function [tile, limits] = blendTile(obj, plan, rowLimits, colLimits)
            %BLENDTILE Blend a rectangular part of the panorama.
            %
            % Syntax
            %   [tile, limits] = obj.blendTile(plan, rowLimits, colLimits)
            %
            % Inputs
            %   plan      - Struct, see prepare.
            %   rowLimits - [first last] canvas row.
            %   colLimits - [first last] canvas column.
            %
            % Outputs
            %   tile   - uint8 image.
            %   limits - Covered part of the canvas, see blend.

            arguments
                obj (1, 1)
                plan (1, 1) struct
                rowLimits (1, 2) double {mustBeInteger, mustBePositive}
                colLimits (1, 2) double {mustBeInteger, mustBePositive}
            end

            like = single(0);
            if plan.useGPU, like = gpuArray(like); end
            [rgb, covered] = obj.blendColors(plan, rowLimits, colLimits, like);
            tile = uint8(255 * rgb); % rounds and limits to 0 ... 255
            if plan.background > 0, tile = tile + plan.background * uint8(~covered); end
            tile = gather(tile);
            rows = gather(any(covered, 2)); cols = gather(any(covered, 1));
            limits = [];

            if any(rows)
                limits = [find(rows, 1), find(rows, 1, 'last'), find(cols, 1), find(cols, 1, 'last')] + ...
                    [rowLimits([1 1]), colLimits([1 1])] - 1;
            end
        end
    end

    methods (Access = private)
        function [tiles, work] = planTiles(obj, plan)
            %PLANTILES Split the canvas into tiles and drop the empty ones.
            %
            % Syntax
            %   [tiles, work] = obj.planTiles(plan)
            %
            % Inputs
            %   plan - Struct of blendPanorama.
            %
            % Outputs
            %   tiles - T-by-4 [firstRow lastRow firstCol lastCol].
            %   work  - T-by-1 image pixels to warp and blend in each tile.

            arguments
                obj (1, 1)
                plan (1, 1) struct
            end

            H = plan.canvas.Size(1); W = plan.canvas.Size(2);
            margin = plan.margin; unit = plan.unit;

            if ~isempty(obj.Options.TileSize)
                side = obj.Options.TileSize;
            elseif plan.useGPU
                g = gpuDevice;
                side = floor(sqrt(0.7 * double(g.AvailableMemory) / obj.BytesPerPixel)) - 2 * margin;
                side = min(max(side, 512), 8192);
                if obj.Options.MaxGPUs > 1 && gpuDeviceCount > 1 % enough tiles to share
                    side = min(side, max(2048, ceil(sqrt(H * W / (4 * min(obj.Options.MaxGPUs, gpuDeviceCount))))));
                end
            else
                side = 1024;
            end

            % Similar tile sizes, aligned with the coarsest band
            rows = obj.splitRange(H, side, unit); cols = obj.splitRange(W, side, unit);
            tiles = zeros(0, 4); work = zeros(0, 1);
            pointArea = H * W / (numel(plan.coverage.X) * numel(plan.coverage.Y));

            for c = 1:size(cols, 1)

                for r = 1:size(rows, 1)
                    boxes = plan.coverage.boxes(rows(r, :), cols(c, :));
                    if ~any(boxes(:, 1)), continue; end
                    inside = plan.coverage.Mask(plan.coverage.Y >= rows(r, 1) & plan.coverage.Y <= rows(r, 2), ...
                        plan.coverage.X >= cols(c, 1) & plan.coverage.X <= cols(c, 2), :);
                    tiles(end + 1, :) = [rows(r, :), cols(c, :)]; %#ok<AGROW>
                    work(end + 1, 1) = nnz(inside) * pointArea + diff(rows(r, :)) * diff(cols(c, :)) + 1; %#ok<AGROW>
                end

            end

        end

        function devices = chooseDevices(obj, plan, work, tileCount)
            %CHOOSEDEVICES GPUs or CPU threads that share the tiles.
            %
            % Syntax
            %   devices = obj.chooseDevices(plan, work, tileCount)
            %
            % Inputs
            %   plan      - Struct of blendPanorama.
            %   work      - Image pixels to blend.
            %   tileCount - Number of tiles.
            %
            % Outputs
            %   devices - GPU indices, the current GPU first; zeros for CPU threads.

            arguments
                obj (1, 1)
                plan (1, 1) struct
                work (1, 1) double
                tileCount (1, 1) double
            end

            if ~plan.useGPU
                % One thread per tile in progress, limited by the free memory
                threads = backgroundPool().NumWorkers;

                try
                    m = memory; % Windows only
                    threads = min(threads, floor(0.5 * m.MemAvailableAllArrays / 1e9));
                catch
                    threads = min(threads, 4);
                end

                devices = zeros(1, max(1, min(threads, tileCount)));
                return
            end

            current = gpuDevice().Index;
            devices = current;
            minWork = 1.5e8; % image pixels per GPU that outweigh the start of a worker
            count = min([obj.Options.MaxGPUs, gpuDeviceCount, tileCount, floor(work / minWork)]);
            if count < 2, return; end

            others = setdiff(1:gpuDeviceCount, current);
            devices = [current, others(1:count - 1)];
        end

        function [tile, limits] = blendOrSplit(obj, plan, source, rowLimits, colLimits)
            %BLENDORSPLIT Blend a tile; split it when the GPU runs out of memory.
            %
            % Syntax
            %   [tile, limits] = obj.blendOrSplit(plan, source, rowLimits, colLimits). Other
            %
            % Description
            %   programs can take GPU memory at any time, so no estimate is safe.
            %
            % Inputs
            %   plan                 - Struct of blendPanorama.
            %   source               - Images in CPU memory.
            %   rowLimits, colLimits - [first last] row and column of the tile.
            %
            % Outputs
            %   tile, limits - See blendTile.

            arguments
                obj (1, 1)
                plan (1, 1) struct
                source cell
                rowLimits (1, 2) double
                colLimits (1, 2) double
            end

            try
                [tile, limits] = obj.blendTile(plan, rowLimits, colLimits);
                return
            catch ME

                if ~plan.useGPU || ~autopanostitch.utils.Gpu.isMemoryError(ME)
                    rethrow(ME);
                end

            end

            plan.images = source; % frees the images kept on the GPU
            len = [diff(rowLimits), diff(colLimits)] + 1;

            if max(len) <= 512
                warning('blendPanorama:GPUMemory', 'Not enough free GPU memory; blending a tile on the CPU instead.');
                plan.useGPU = false;
                if ~isempty(plan.seams), plan.seams.labels = gather(plan.seams.labels); end
                [tile, limits] = obj.blendTile(plan, rowLimits, colLimits);
                return
            end

            half = ceil(max(len) / 2);

            if len(1) >= len(2)
                [a, la] = obj.blendOrSplit(plan, source, [rowLimits(1), rowLimits(1) + half - 1], colLimits);
                [b, lb] = obj.blendOrSplit(plan, source, [rowLimits(1) + half, rowLimits(2)], colLimits);
                tile = [a; b];
            else
                [a, la] = obj.blendOrSplit(plan, source, rowLimits, [colLimits(1), colLimits(1) + half - 1]);
                [b, lb] = obj.blendOrSplit(plan, source, rowLimits, [colLimits(1) + half, colLimits(2)]);
                tile = [a, b];
            end

            limits = obj.joinLimits(la, lb);
        end
    end

    methods (Static, Access = private)
        function parts = splitRange(n, side, unit)
            %SPLITRANGE Split 1:n into parts of similar length.
            %
            % Syntax
            %   parts = obj.splitRange(n, side, unit)
            %
            % Inputs
            %   n    - Number of pixels.
            %   side - Largest length of a part.
            %   unit - Parts start on multiples of this number, if side allows it.
            %
            % Outputs
            %   parts - P-by-2 [first last].

            arguments
                n (1, 1) double {mustBeInteger, mustBePositive}
                side (1, 1) double {mustBePositive}
                unit (1, 1) double {mustBePositive}
            end

            side = min(max(side, 64), n);
            step = min(ceil(n / ceil(n / side) / unit) * unit, max(floor(side / unit) * unit, unit));
            first = (1:step:n)';
            parts = [first, min(first + step - 1, n)];
        end

        function images = keepOnGPU(images, source, needed, budget)
            %KEEPONGPU Upload the images of a tile and drop the ones not needed.
            %
            % Syntax
            %   images = obj.keepOnGPU(images, source, needed, budget)
            %
            % Inputs
            %   images - Cell array of images, some of them gpuArrays.
            %   source - The same images in CPU memory.
            %   needed - N-by-1 logical, images of the next tile.
            %   budget - Largest number of bytes to keep on the GPU.
            %
            % Outputs
            %   images - Updated cell array; images over the budget stay in CPU memory.

            arguments
                images cell
                source cell
                needed (:, 1) logical
                budget (1, 1) double
            end

            onGPU = reshape(cellfun(@isgpuarray, images), [], 1);

            for i = find(onGPU & ~needed)'
                images{i} = source{i};
            end

            used = 0;

            for i = find(needed)'
                used = used + numel(source{i});
                if used > budget, break; end
                if ~isgpuarray(images{i}), images{i} = gpuArray(source{i}); end
            end

        end

        function limits = joinLimits(a, b)
            %JOINLIMITS Smallest box around two boxes.
            %
            % Syntax
            %   limits = obj.joinLimits(a, b)
            %
            % Inputs
            %   a, b - [firstRow lastRow firstCol lastCol] or [].
            %
            % Outputs
            %   limits - Box of the same form, [] if both are empty.

            arguments
                a (:, :) double
                b (:, :) double
            end

            both = [a; b];
            limits = [];
            if isempty(both), return; end
            limits = [min(both(:, 1)), max(both(:, 2)), min(both(:, 3)), max(both(:, 4))];
        end
    end
end

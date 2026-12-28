classdef MultibandBlender < autopanostitch.blending.Blender
    %MULTIBANDBLENDER Blends fine details over short and coarse ones over long distances.
    %
    % Syntax
    %   blender = autopanostitch.blending.MultibandBlender(options)
    %
    % Description
    %   With seams, every pixel belongs to one image and the bands hide the steps along
    %   the seams. Without seams, the images are averaged with smooth weights.
    %
    % Inputs
    %   options - RenderOptions object.
    %
    % See also: autopanostitch.blending.Blender, autopanostitch.blending.SeamFinder

    properties (SetAccess = private)
        SeamFinder
    end

    methods
        function obj = MultibandBlender(options)
            arguments
                options (1, 1) autopanostitch.rendering.RenderOptions = autopanostitch.rendering.RenderOptions()
            end

            obj.Options = options;
            obj.BytesPerPixel = 150;
            obj.SeamFinder = autopanostitch.blending.SeamFinder.create(options.Blending.SeamFinder, options.Gains);
        end
    end

    methods (Access = protected)
        function plan = prepare(obj, plan)
            %PREPARE Find the seams and choose the bands.
            %
            % Syntax
            %   plan = obj.prepare(plan)
            %
            % Inputs
            %   plan - Struct, see prepare in Blender.
            %
            % Outputs
            %   plan - The struct with seams, featherBase, bands, sigma, margin and unit.

            arguments
                obj (1, 1)
                plan (1, 1) struct
            end

            settings = obj.Options.Blending;
            mostBands = max(1, floor(log2(min(plan.canvas.Size))));
            plan.seams = autopanostitch.utils.Gpu.tryOnGpu(@(useGPU) obj.SeamFinder.find( ...
                plan.images, plan.canvas, plan.coverage, plan.gains, useGPU), plan.useGPU);
            plan.featherBase = settings.SeamBase == "feather";

            if ~isempty(plan.seams)
                plan.bands = min(settings.SeamBands, mostBands);
            else
                plan.bands = min(settings.Bands, mostBands);
                plan.sigma = settings.Sigma;
            end

            [plan.margin, plan.unit] = autopanostitch.blending.ImagePyramid.margin(plan.bands, plan.sigma);
        end

        function [rgb, covered] = blendColors(obj, plan, rowLimits, colLimits, like)
            %BLENDCOLORS Multi-band blending with a Laplacian pyramid.
            %
            % Syntax
            %   [rgb, covered] = obj.blendColors(plan, rowLimits, colLimits, like)
            %
            % Description
            %   'seams' takes each pixel from the image that findSeams chose, 'smooth'
            %   from the weighted average of all images.
            %
            % Inputs
            %   plan                 - See blendTile.
            %   rowLimits, colLimits - See blendTile.
            %   like                 - Single scalar or gpuArray scalar, sets the device.
            %
            % Outputs
            %   rgb     - h-by-w-by-3 single colors, 0 outside the images.
            %   covered - h-by-w logical, true where at least one image is visible.

            arguments
                obj (1, 1)
                plan (1, 1) struct
                rowLimits (1, 2) double
                colLimits (1, 2) double
                like (1, 1) {mustBeNumeric}
            end

            bySeams = ~isempty(plan.seams);
            bands = plan.bands; sigma = plan.sigma;
            margin = plan.margin; unit = plan.unit; % boxes start on multiples of unit so that all bands line up

            % Tile with margins: rows top+1 ... top+h, columns left+1 ... left+w
            top = max(0, floor((rowLimits(1) - 1 - margin) / unit) * unit);
            left = max(0, floor((colLimits(1) - 1 - margin) / unit) * unit);
            h = ceil(min(rowLimits(2) + margin, plan.canvas.Size(1)) / unit) * unit - top;
            w = ceil(min(colLimits(2) + margin, plan.canvas.Size(2)) / unit) * unit - left;

            boxes = plan.coverage.boxes(top + [1 h], left + [1 w]) - [top top left left];
            near = find(boxes(:, 1) > 0)';

            [total, labels] = obj.pixelWeights(plan, boxes, top, left, [h w], like);
            covered = total > 0;

            % ---- Multi-band blending, one image at a time ----
            num = cell(1, bands); den = cell(1, bands);

            for l = 1:bands
                num{l} = zeros(h / 2 ^ (l - 1), w / 2 ^ (l - 1), 3, 'like', like);
                if bySeams, den{l} = zeros(h / 2 ^ (l - 1), w / 2 ^ (l - 1), 'like', like); end
            end

            gap = 3 * unit; % reach of a weight through the pyramid

            for i = near
                box = boxes(i, :);

                if bySeams && ~plan.featherBase % only the part of the image that is used
                    box = obj.usedBox(labels, i, box);
                    if isempty(box), continue; end
                end

                r0 = max(0, floor((box(1) - 1 - gap) / unit) * unit); r1 = min(h, ceil((box(2) + gap) / unit) * unit);
                c0 = max(0, floor((box(3) - 1 - gap) / unit) * unit); c1 = min(w, ceil((box(4) + gap) / unit) * unit);
                rows = r0 + 1:r1; cols = c0 + 1:c1;

                [G, weight] = plan.canvas.warp(plan.images{i}, i, left + cols, top + rows, ...
                    'UseGPU', plan.useGPU, 'Extend', bySeams);
                G = G .* reshape(plan.gains(i, :), 1, 1, 3);
                baseWeight = [];

                if bySeams

                    if ~isempty(plan.seams.maps)
                        G = G .* autopanostitch.blending.GridTools.sampleClamped(plan.seams.maps(:, :, i), plan.seams.xBlock, plan.seams.yBlock, ...
                            left + cols, top + rows, like);
                    end

                    if plan.featherBase, baseWeight = weight; end
                    weight = cast(labels(rows, cols) == i, 'like', like);
                else
                    weight = weight ./ max(total(rows, cols), 1e-8);
                end

                for l = 1:bands
                    rl = r0 / 2 ^ (l - 1) + (1:size(G, 1)); cl = c0 / 2 ^ (l - 1) + (1:size(G, 2));

                    if l < bands
                        next = autopanostitch.blending.ImagePyramid.down(G, 'replicate', sigma);
                        num{l}(rl, cl, :) = autopanostitch.blending.ImagePyramid.addDetail(num{l}(rl, cl, :), G, next, weight, sigma);
                    else
                        if ~isempty(baseWeight), weight = baseWeight; end
                        num{l}(rl, cl, :) = num{l}(rl, cl, :) + G .* weight;
                    end

                    if bySeams, den{l}(rl, cl) = den{l}(rl, cl) + weight; end

                    if l < bands
                        G = next;
                        weight = autopanostitch.blending.ImagePyramid.down(weight, 0, sigma);
                        if ~isempty(baseWeight), baseWeight = autopanostitch.blending.ImagePyramid.down(baseWeight, 0, sigma); end
                    end

                end

            end

            clear G next weight baseWeight total labels

            % ---- Collapse the pyramid ----
            for l = bands:-1:1
                band = num{l}; num{l} = [];
                if bySeams, band = band ./ max(den{l}, realmin('single')); den{l} = []; end
                if l < bands, band = band + autopanostitch.blending.ImagePyramid.up(rgb, sigma); end
                rgb = band;
            end

            % Without the margins
            rows = (rowLimits(1):rowLimits(2)) - top; cols = (colLimits(1):colLimits(2)) - left;
            covered = covered(rows, cols);
            rgb = rgb(rows, cols, :) .* covered;
        end
    end

    methods (Access = private)
        function [total, labels] = pixelWeights(obj, plan, boxes, top, left, siz, like)
            %PIXELWEIGHTS Image shown at each pixel, or the sum of the weights.
            %
            % Syntax
            %   [total, labels] = obj.pixelWeights(plan, boxes, top, left, siz, like)
            %
            % Inputs
            %   plan      - See blendTile.
            %   boxes     - N-by-4 part of the tile that each image covers, 0: none.
            %   top, left - Canvas rows and columns before the tile.
            %   siz       - [height width] of the tile.
            %   like      - Single scalar or gpuArray scalar, sets the device.
            %
            % Outputs
            %   total  - h-by-w sum of the weights ('smooth') or best score ('seams');
            %            0 where no image is visible.
            %   labels - h-by-w index of the image shown ('seams'), otherwise empty.

            arguments
                obj (1, 1)
                plan (1, 1) struct
                boxes (:, 4) double
                top (1, 1) double
                left (1, 1) double
                siz (1, 2) double
                like (1, 1) {mustBeNumeric}
            end

            bySeams = ~isempty(plan.seams);
            total = zeros(siz, 'like', like);
            labels = zeros(siz * bySeams, 'like', cast(like, 'uint16'));
            if bySeams, wanted = cast(plan.seams.labels, 'like', labels); end

            for i = find(boxes(:, 1) > 0)'
                rows = boxes(i, 1):boxes(i, 2); cols = boxes(i, 3):boxes(i, 4);
                [~, weight] = plan.canvas.warp([], i, left + cols, top + rows, 'UseGPU', plan.useGPU);

                if bySeams
                    [total(rows, cols), labels(rows, cols)] = obj.betterLabel(total(rows, cols), labels(rows, cols), ...
                        weight, i, wanted, plan.seams.x, plan.seams.y, left + cols, top + rows);
                else
                    total(rows, cols) = total(rows, cols) + weight;
                end

            end

        end
    end

    methods (Static, Access = private)
        function box = usedBox(labels, i, box)
            %USEDBOX Part of a box in which an image is shown.
            %
            % Syntax
            %   box = obj.usedBox(labels, i, box)
            %
            % Inputs
            %   labels - h-by-w index of the image shown at each pixel.
            %   i      - Image index.
            %   box    - [firstRow lastRow firstCol lastCol] to search.
            %
            % Outputs
            %   box - Smaller box, [] if the image is not shown.

            arguments
                labels (:, :) {mustBeNumeric}
                i (1, 1) double
                box (1, 4) double
            end

            own = labels(box(1):box(2), box(3):box(4)) == i;
            r = gather(any(own, 2)); c = gather(any(own, 1));

            if any(r)
                box = [box(1) + [find(r, 1), find(r, 1, 'last')], box(3) + [find(c, 1), find(c, 1, 'last')]] - 1;
            else
                box = [];
            end

        end

        function [best, labels] = betterLabel(best, labels, weight, i, wanted, xL, yL, x, y)
            %BETTERLABEL Give pixels to image i where its label score is the highest.
            %
            % Syntax
            %   [best, labels] = obj.betterLabel(best, labels, weight, i, wanted, xL, yL, x, y)
            %
            % Description
            %   enlarges the seams with a straight border instead of steps.
            %
            % Inputs
            %   best   - Best score so far, h-by-w single.
            %   labels - Image index of the best score, h-by-w uint16.
            %   weight - Blending weight of image i; decides pixels that no label covers.
            %   i      - Image index.
            %   wanted - Reduced label image from findSeams.
            %   xL, yL - Canvas columns and rows of the reduced labels.
            %   x, y   - Canvas columns and rows of the h-by-w pixels.
            %
            % Outputs
            %   best, labels - Updated inputs.

            arguments
                best (:, :) {mustBeNumeric}
                labels (:, :) {mustBeNumeric}
                weight (:, :) {mustBeNumeric}
                i (1, 1) double
                wanted (:, :) {mustBeNumeric}
                xL (1, :) double
                yL (1, :) double
                x (1, :) double
                y (1, :) double
            end

            if ~isgpuarray(best)
                score = (autopanostitch.blending.GridTools.sampleClamped(wanted == i, xL, yL, x, y, single(0)) + 1e-3 * weight) .* (weight > 0);
                take = score > best;
                best(take) = score(take); labels(take) = i;
                return
            end

            % Position between the reduced labels: before + fraction
            [hL, wL] = size(wanted);
            r = min(max((y(:) - yL(1)) / max(yL(end) - yL(1), 1) * (hL - 1), 0), hL - 1);
            c = min(max((x - xL(1)) / max(xL(end) - xL(1), 1) * (wL - 1), 0), wL - 1);
            r0 = min(floor(r), max(hL - 2, 0)); c0 = min(floor(c), max(wL - 2, 0));
            index = uint16(i); downStep = double(hL > 1); rightStep = double(wL > 1);
            [best, labels] = arrayfun(@compare, best, labels, weight, gpuArray(single(r0 + 1)), gpuArray(single(r - r0)), ...
                gpuArray(single(c0 + 1)), gpuArray(single(c - c0)));

            function [best, label] = compare(best, label, weight, row, fr, col, fc)
                %COMPARE Score of one pixel (GPU kernel).
                %
                % Syntax
                %   [best, label] = compare(best, label, weight, row, fr, col, fc)
                %
                % Inputs
                %   best, label, weight - Values of the pixel.
                %   row, col            - Reduced label before the pixel.
                %   fr, fc              - Distance to it in [0,1].
                %
                % Outputs
                %   best, label - Updated values.
                if weight > 0
                    score = (1 - fc) * ((1 - fr) * single(wanted(row, col) == index) + ...
                        fr * single(wanted(row + downStep, col) == index)) + ...
                        fc * ((1 - fr) * single(wanted(row, col + rightStep) == index) + ...
                        fr * single(wanted(row + downStep, col + rightStep) == index)) + single(1e-3) * weight;

                    if score > best
                        best = score; label = index;
                    end

                end

            end

        end
    end
end

classdef PanoramaRenderer
    %PANORAMARENDERER Draws a panorama in one projection.
    %
    % Syntax
    %   renderer = autopanostitch.rendering.PanoramaRenderer(options, log)
    %   result = renderer.render(images, cameras, name, reference)
    %
    % Inputs
    %   options - RenderOptions object.
    %   log     - MessageLog object (default: a silent one).
    %
    % See also: autopanostitch.rendering.Canvas, autopanostitch.blending.GainCompensator, autopanostitch.blending.Blender

    properties (SetAccess = immutable)
        Options (1, 1) autopanostitch.rendering.RenderOptions
        Log
    end

    methods
        function obj = PanoramaRenderer(options, log)
            arguments
                options (1, 1) autopanostitch.rendering.RenderOptions = autopanostitch.rendering.RenderOptions()
                log (1, 1) autopanostitch.utils.MessageLog = autopanostitch.utils.MessageLog()
            end

            obj.Options = options;
            obj.Log = log;
        end

        function result = render(obj, images, cameras, name, reference)
            %RENDER Draw the panorama.
            %
            % Syntax
            %   result = obj.render(images, cameras, name, reference)
            %
            % Inputs
            %   images    - 1-by-N cell array of images.
            %   cameras   - 1-by-N Camera array that matches the image sizes.
            %   name      - Projection name or "auto". Flat scans look the same in all.
            %   reference - Reference image.
            %
            % Outputs
            %   result - Struct with the fields
            %              panorama   - H-by-W-by-3 uint8 image without empty border; []
            %                           if the memory is too small
            %              projection - name of the projection that was used
            %              canvas     - Canvas object
            %              crop       - [firstRow lastRow firstCol lastCol] of the
            %                           panorama on the canvas
            %              coverage   - Coverage object of the canvas
            %              useGPU     - true: the GPU was used.

            arguments
                obj (1, 1)
                images (1, :) cell
                cameras (1, :) autopanostitch.rendering.Camera
                name (1, 1) string
                reference (1, 1) double {mustBeInteger, mustBePositive}
            end

            options = obj.Options;
            useGPU = options.UseGPU && autopanostitch.utils.Gpu.isAvailable();
            result = struct('panorama', [], 'projection', name, 'canvas', [], 'crop', [], ...
                'coverage', [], 'useGPU', useGPU);

            % ---- Canvas; smaller images if the panorama has to be reduced ----
            timer = tic;
            rig = autopanostitch.rendering.CameraRig(cameras, obj.sizesOf(images));
            [projection, result.projection] = obj.chooseProjection(rig, name);
            findCoverage = @(canvas) autopanostitch.utils.Gpu.tryOnGpu( ...
                @(useGPU) autopanostitch.blending.Coverage(canvas, useGPU), useGPU);
            canvas = projection.createCanvas(rig, reference, options);
            coverage = findCoverage(canvas);
            scale = obj.outputScale(canvas, coverage);

            if scale < 1
                % Reducing the images first avoids aliasing and saves time and memory
                images = cellfun(@(I) imresize(I, max(2, round(size(I, 1:2) * scale))), images, 'UniformOutput', false);
                cameras = cameras.scaledTo(reference, rig.ImageSizes, obj.sizesOf(images));
                rig = autopanostitch.rendering.CameraRig(cameras, obj.sizesOf(images));
                options.Resolution = options.Resolution * scale;
                canvas = projection.createCanvas(rig, reference, options);
                coverage = findCoverage(canvas);
            end

            obj.Log.add('Panorama canvas of %d x %d pixels : %f seconds\n', canvas.Size(2), canvas.Size(1), toc(timer));

            % ---- Gains and blending ----
            gains = ones(numel(images), 3, 'single');

            if options.Gains.Enabled
                timer = tic;
                compensator = autopanostitch.blending.GainCompensator(options.Gains);
                gains = autopanostitch.utils.Gpu.tryOnGpu( ...
                    @(useGPU) compensator.compute(images, canvas, coverage, useGPU), useGPU);
                obj.Log.add('Gain compensation time : %f seconds\n', toc(timer));
            end

            timer = tic;

            try
                [panorama, covered] = autopanostitch.blending.Blender.create(options).blend(images, canvas, coverage, gains);
            catch ME
                if ~strcmp(ME.identifier, 'MATLAB:nomem'), rethrow(ME); end
                warning('autopanostitch:PanoramaRenderer:Memory', ...
                    'Skipping panorama (allocation failed): %s', ME.message);
                return
            end

            obj.Log.add('Rendering with %s blending time : %f seconds\n', options.Blending.Method, toc(timer));

            % ---- Remove the empty border: the outermost image pixels touch the edges ----
            result.canvas = canvas;
            result.coverage = coverage;
            result.crop = [1, canvas.Size(1), 1, canvas.Size(2)];

            if ~isempty(covered)
                result.crop = covered;
                panorama = panorama(covered(1):covered(2), covered(3):covered(4), :);
            end

            result.panorama = panorama;
        end
    end

    methods (Access = private)
        function [projection, name] = chooseProjection(obj, rig, name)
            %CHOOSEPROJECTION Projection object for a name, "auto" or a flat scan.
            %
            % Syntax
            %   [projection, name] = obj.chooseProjection(rig, name)
            %
            % Inputs
            %   rig  - CameraRig object.
            %   name - Projection name or "auto".
            %
            % Outputs
            %   projection - Projection object.
            %   name       - Its name: the input, unless another one had to be chosen.

            arguments
                obj (1, 1)
                rig (1, 1) autopanostitch.rendering.CameraRig
                name (1, 1) string
            end

            isAuto = strcmpi(name, "auto");

            if rig.Cameras(1).IsPlanar
                projection = autopanostitch.projections.FlatScan();
                if isAuto, name = projection.Name; end
                return
            end

            if isAuto
                [projection, message] = autopanostitch.projections.Projection.choose(rig);
                obj.Log.add('%s', message);
                name = projection.Name;
            else
                projection = autopanostitch.projections.Projection.create(name);
            end

            if projection.Name ~= "planar" || ~rig.exceedsPlane(), return, end
            action = 'Parts of the scene will be missing.';

            if obj.Options.Panorama.PlanarWideAction == "cylindrical"
                projection = autopanostitch.projections.Cylindrical();
                name = projection.Name;
                action = 'Rendering cylindrical instead.';
            end

            warning('autopanostitch:PanoramaRenderer:PlanarTooWide', ...
                'Panorama spans %.0f deg horizontally; a planar projection must stay below 180 deg. %s', ...
                rad2deg(rig.span()), action);
        end

        function scale = outputScale(obj, canvas, coverage)
            %OUTPUTSCALE Reduction that meets the scale and size settings.
            %
            % Syntax
            %   scale = obj.outputScale(canvas, coverage)
            %
            % Inputs
            %   canvas   - Canvas object at full size.
            %   coverage - Coverage object of the canvas.
            %
            % Outputs
            %   scale - Factor for the images, 1 or less.

            arguments
                obj (1, 1)
                canvas (1, 1) autopanostitch.rendering.Canvas
                coverage (1, 1) autopanostitch.blending.Coverage
            end

            settings = obj.Options.Panorama;
            scale = min(1, settings.Scale / 100);

            if canvas.Projection.IsStretched
                scale = min(scale, sqrt(obj.Options.MaxMegapixel * 1e6 / prod(canvas.Size)));
            end

            sizeLimit = [settings.MaxHeight, settings.MaxWidth];
            if all(isinf(sizeLimit)), return, end

            % The limits apply to the panorama without its empty border
            outputSize = canvas.Size;
            boxes = coverage.boxes([1 canvas.Size(1)], [1 canvas.Size(2)]);
            boxes = boxes(boxes(:, 1) > 0, :);

            if ~isempty(boxes)
                outputSize = [max(boxes(:, 2)) - min(boxes(:, 1)), max(boxes(:, 4)) - min(boxes(:, 3))] + 1;
            end

            % Pixels that do not shrink with the panorama: 2 for rounding, and EdgePad
            % where the images reach the canvas edge
            padding = max([2, 2], (outputSize >= canvas.Size - 1) .* (2 * canvas.EdgePad + 2));

            if any(outputSize * scale + padding - 2 > sizeLimit)
                scale = min([scale, max(sizeLimit - padding, 1) ./ outputSize]);
            end
        end
    end

    methods (Static)
        function sizes = sizesOf(images)
            %SIZESOF Sizes of a list of images.
            %
            % Syntax
            %   sizes = PanoramaRenderer.sizesOf(images)
            %
            % Inputs
            %   images - 1-by-N cell array of images.
            %
            % Outputs
            %   sizes - N-by-3 array [height width channels].

            arguments
                images (1, :) cell
            end

            sizes = cell2mat(cellfun(@(I) size(I, 1:3), images(:), 'UniformOutput', false));
        end
    end
end

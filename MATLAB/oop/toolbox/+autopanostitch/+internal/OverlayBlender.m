classdef OverlayBlender < autopanostitch.Blender
    %OVERLAYBLENDER One image per pixel without a transition.
    %
    % See also: autopanostitch.Blender

    methods
        function obj = OverlayBlender(options)
            arguments
                options (1, 1) autopanostitch.internal.RenderOptions = autopanostitch.internal.RenderOptions()
            end

            obj.Options = options;
        end
    end

    methods (Access = protected)
        function plan = prepare(obj, plan)
            %PREPARE Choose the image that wins an overlap, see Blender.

            plan.policy = obj.Options.OverlapPolicy;

            if plan.policy == ""
                plan.policy = "last";
                if isa(plan.canvas.Projection, 'autopanostitch.projections.FlatScan'), plan.policy = "maxweight"; end
            end
        end

        function [rgb, covered] = blendColors(~, plan, rowLimits, colLimits, like)
            %BLENDCOLORS Blend the pixels of a tile, see Blender.

            top = rowLimits(1) - 1; left = colLimits(1) - 1;
            h = rowLimits(2) - top; w = colLimits(2) - left;
            boxes = plan.coverage.boxes(rowLimits, colLimits);
            rgb = zeros(h, w, 3, 'like', like);
            best = zeros(h, w, 'like', like); % weight of the image that is shown

            for i = find(boxes(:, 1) > 0)'
                x = boxes(i, 3):boxes(i, 4); y = boxes(i, 1):boxes(i, 2);
                rows = y - top; cols = x - left;
                [color, weight] = plan.canvas.warp(plan.images{i}, i, x, y, UseGPU = plan.useGPU, ...
                    Feather = plan.policy ~= "maxangle");
                color = color .* reshape(plan.gains(i, :), 1, 1, 3);
                sofar = best(rows, cols);

                switch plan.policy
                    case "last", take = weight > 0;
                    case "first", take = weight > 0 & sofar == 0;
                    otherwise, take = weight > sofar; % "maxangle" and "maxweight"
                end

                rgb(rows, cols, :) = color .* take + rgb(rows, cols, :) .* ~take;
                best(rows, cols) = weight .* take + sofar .* ~take;
            end

            covered = best > 0;
        end
    end
end

classdef LinearBlender < autopanostitch.Blender
    %LINEARBLENDER Weighted average of all images.
    %
    % See also: autopanostitch.Blender

    methods
        function obj = LinearBlender(options)
            arguments
                options (1, 1) autopanostitch.internal.RenderOptions = autopanostitch.internal.RenderOptions()
            end

            obj.Options = options;
        end
    end

    methods (Access = protected)
        function [rgb, covered] = blendColors(~, plan, rowLimits, colLimits, like)
            %BLENDCOLORS Blend the pixels of a tile, see Blender.

            top = rowLimits(1) - 1; left = colLimits(1) - 1;
            h = rowLimits(2) - top; w = colLimits(2) - left;
            boxes = plan.coverage.boxes(rowLimits, colLimits);
            rgb = zeros(h, w, 3, 'like', like);
            total = zeros(h, w, 'like', like); % sum of the weights

            for i = find(boxes(:, 1) > 0)'
                x = boxes(i, 3):boxes(i, 4); y = boxes(i, 1):boxes(i, 2);
                rows = y - top; cols = x - left;
                [color, weight] = plan.canvas.warp(plan.images{i}, i, x, y, UseGPU = plan.useGPU);
                color = color .* reshape(plan.gains(i, :), 1, 1, 3);
                rgb(rows, cols, :) = rgb(rows, cols, :) + color .* weight;
                total(rows, cols) = total(rows, cols) + weight;
            end

            covered = total > 0;
            rgb = rgb ./ max(total, realmin('single'));
        end
    end
end

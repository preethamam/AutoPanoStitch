classdef LinearBlender < autopanostitch.blending.Blender
    %LINEARBLENDER Weighted average of all images.
    %
    % Syntax
    %   blender = autopanostitch.blending.LinearBlender(options)
    %
    % Inputs
    %   options - RenderOptions object.
    %
    % See also: autopanostitch.blending.Blender

    methods
        function obj = LinearBlender(options)
            arguments
                options (1, 1) autopanostitch.rendering.RenderOptions = autopanostitch.rendering.RenderOptions()
            end

            obj.Options = options;
        end
    end

    methods (Access = protected)
        function [rgb, covered] = blendColors(~, plan, rowLimits, colLimits, like)
            %BLENDCOLORS Blend the pixels of a tile with a weighted average.
            %
            % Syntax
            %   [rgb, covered] = obj.blendColors(plan, rowLimits, colLimits, like)
            %
            % Inputs
            %   plan      - Struct, see prepare in Blender.
            %   rowLimits - [first last] canvas row of the tile.
            %   colLimits - [first last] canvas column of the tile.
            %   like      - Prototype that sets the class and the device.
            %
            % Outputs
            %   rgb     - H-by-W-by-3 colors in [0,1].
            %   covered - H-by-W logical, true where an image covers the pixel.

            arguments
                ~
                plan (1, 1) struct
                rowLimits (1, 2) double
                colLimits (1, 2) double
                like {mustBeNumeric}
            end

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

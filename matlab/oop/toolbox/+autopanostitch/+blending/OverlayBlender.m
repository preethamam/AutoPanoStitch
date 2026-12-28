classdef OverlayBlender < autopanostitch.blending.Blender
    %OVERLAYBLENDER One image per pixel without a transition.
    %
    % Syntax
    %   blender = autopanostitch.blending.OverlayBlender(options)
    %
    % Inputs
    %   options - RenderOptions object.
    %
    % See also: autopanostitch.blending.Blender

    methods
        function obj = OverlayBlender(options)
            arguments
                options (1, 1) autopanostitch.rendering.RenderOptions = autopanostitch.rendering.RenderOptions()
            end

            obj.Options = options;
        end
    end

    methods (Access = protected)
        function plan = prepare(obj, plan)
            %PREPARE Choose the image that wins an overlap.
            %
            % Syntax
            %   plan = obj.prepare(plan)
            %
            % Inputs
            %   plan - Struct, see prepare in Blender.
            %
            % Outputs
            %   plan - The struct with the new field policy: "last" | "first" | "maxangle"
            %          | "maxweight".

            arguments
                obj (1, 1)
                plan (1, 1) struct
            end

            plan.policy = obj.Options.OverlapPolicy;

            if plan.policy == ""
                plan.policy = "last";
                if isa(plan.canvas.Projection, 'autopanostitch.projections.FlatScan'), plan.policy = "maxweight"; end
            end
        end

        function [rgb, covered] = blendColors(~, plan, rowLimits, colLimits, like)
            %BLENDCOLORS Copy the pixels of a tile from the image that wins.
            %
            % Syntax
            %   [rgb, covered] = obj.blendColors(plan, rowLimits, colLimits, like)
            %
            % Inputs
            %   plan      - Struct, see prepare in Blender; also uses the field policy.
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

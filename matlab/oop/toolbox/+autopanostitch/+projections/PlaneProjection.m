classdef (Abstract) PlaneProjection < autopanostitch.projections.Projection
    %PLANEPROJECTION Surfaces that are planes, seen from the center or a pole.
    %
    % Description
    %   Subclasses give the depth that x and y are divided by.
    %
    % See also: autopanostitch.projections.Planar, autopanostitch.projections.Stereographic

    methods (Abstract, Access = protected)
        % Depth that x and y are divided by for the bounds.
        %
        % Inputs
        %   rays - 3-by-P rays in the coordinates of the view
        %
        % Outputs
        %   z - 1-by-P depths, NaN where the bounds must ignore the ray
        z = usableDepth(obj, rays)

        % View of the canvas.
        %
        % Inputs
        %   rig       - CameraRig object
        %   rays      - 3-by-P-by-N world directions of the images
        %   reference - Reference image
        %   options   - RenderOptions object
        %
        % Outputs
        %   view - 3-by-3 rotation from the world to the view
        view = chooseView(obj, rig, rays, reference, options)
    end

    methods (Access = protected)
        function layout = arrange(obj, rig, reference, options)
            %ARRANGE View and limits on the plane.
            %
            % Syntax
            %   layout = obj.arrange(rig, reference, options)
            %
            % Inputs
            %   rig       - CameraRig object.
            %   reference - Reference image.
            %   options   - RenderOptions object.
            %
            % Outputs
            %   layout - Struct, see emptyLayout.

            arguments
                obj (1, 1)
                rig (1, 1) autopanostitch.rendering.CameraRig
                reference (1, 1) double
                options (1, 1) autopanostitch.rendering.RenderOptions
            end

            layout = obj.emptyLayout(rig);
            rays = rig.rays(512);
            layout.View = obj.chooseView(rig, rays, reference, options);
            limits = obj.adjustLimits(obj.viewLimits(rays, layout.View, options), rig, layout.View, options);
            layout.Limits = obj.padLimits(limits, options);
            layout.EdgePad = options.PixelPad;
        end

        function limits = adjustLimits(~, limits, ~, ~, ~)
            %ADJUSTLIMITS Change the bounds; unchanged by default.
            %
            % Syntax
            %   limits = obj.adjustLimits(limits, rig, view, options)
            %
            % Inputs
            %   limits  - [aMin bMin; aMax bMax].
            %   rig     - CameraRig object.
            %   view    - 3-by-3 rotation from the world to the view.
            %   options - RenderOptions object.
            %
            % Outputs
            %   limits - Changed bounds.

            arguments
                ~
                limits (2, 2) double
                ~
                ~
                ~
            end
        end

        function view = smallestView(obj, rig, rays, options)
            %SMALLESTVIEW View of the input image that gives the smallest canvas.
            %
            % Syntax
            %   view = obj.smallestView(rig, rays, options)
            %
            % Inputs
            %   rig     - CameraRig object.
            %   rays    - 3-by-P-by-N world directions of the images.
            %   options - RenderOptions object.
            %
            % Outputs
            %   view - 3-by-3 rotation from the world to the view.

            arguments
                obj (1, 1)
                rig (1, 1) autopanostitch.rendering.CameraRig
                rays (3, :, :) double
                options (1, 1) autopanostitch.rendering.RenderOptions
            end

            area = zeros(1, numel(rig.Cameras));

            for i = 1:numel(rig.Cameras)
                limits = obj.padLimits(obj.viewLimits(rays, rig.Cameras(i).R, options), options);
                area(i) = prod(limits(2, :) - limits(1, :));
            end

            [~, best] = min(area);
            view = rig.Cameras(best).R;
        end

        function limits = viewLimits(obj, rays, view, options)
            %VIEWLIMITS Robust bounds of the images on the plane.
            %
            % Syntax
            %   limits = obj.viewLimits(rays, view, options)
            %
            % Inputs
            %   rays    - 3-by-P-by-N world directions of the images.
            %   view    - 3-by-3 rotation from the world to the view.
            %   options - RenderOptions object; uses RobustPct and UvAbsCap.
            %
            % Outputs
            %   limits - [aMin bMin; aMax bMax].

            arguments
                obj (1, 1)
                rays (3, :, :) double
                view (3, 3) double
                options (1, 1) autopanostitch.rendering.RenderOptions
            end

            P = size(rays, 2); N = size(rays, 3);
            q = view * reshape(rays, 3, []);
            z = obj.usableDepth(q);
            limits = zeros(2);

            for k = 1:2
                s = min(max(q(k, :) ./ z, -options.UvAbsCap), options.UvAbsCap);
                s = sort(reshape(s, P, N), 1); % NaN last
                n = sum(~isnan(s), 1);
                s = s(:, n > 0); n = n(n > 0);
                ends = [Inf, -Inf];

                for e = 1:2
                    if isempty(n), break, end

                    % Percentile of each image, interpolated like prctile
                    pos = min(max(options.RobustPct(e) / 100 * n + 0.5, 1), n);
                    k0 = floor(pos); f = pos - k0; offset = (0:numel(n) - 1) * P;
                    values = s(k0 + offset) .* (1 - f) + s(min(k0 + 1, n) + offset) .* f;
                    if e == 1, ends(1) = min(values); else, ends(2) = max(values); end
                end

                if ~(ends(1) < ends(2)), ends = [-1, 1]; end % nothing usable
                limits(:, k) = ends;
            end
        end

        function limits = padLimits(~, limits, options)
            %PADLIMITS Add the margin and the border.
            %
            % Syntax
            %   limits = obj.padLimits(limits, options)
            %
            % Inputs
            %   limits  - [aMin bMin; aMax bMax].
            %   options - RenderOptions object.
            %
            % Outputs
            %   limits - Wider bounds.

            arguments
                ~
                limits (2, 2) double
                options (1, 1) autopanostitch.rendering.RenderOptions
            end

            pad = options.Margin * (limits(2, :) - limits(1, :)) + options.PixelPad / options.Resolution;
            limits = limits + [-pad; pad];
        end
    end
end

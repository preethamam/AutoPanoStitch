classdef (Abstract) Projection
    %PROJECTION Surface that a panorama is drawn on.
    %
    % Syntax
    %   projection = autopanostitch.projections.Projection.create(name)
    %   canvas = projection.createCanvas(rig, reference, options)
    %
    % Description
    %   Every subclass has the formulas of one surface in both directions, next to
    %   each other: toSurface from a viewing ray to the surface position (a, b), and
    %   toRays back. Transverse projections use the same formulas with the right and
    %   down axes swapped.
    %
    % See also: autopanostitch.rendering.Canvas, autopanostitch.settings.Panorama

    properties (SetAccess = protected)
        % Name as in the setting Panorama.Projection
        Name (1, 1) string = ""
        % true: right and down are swapped
        IsTransposed (1, 1) logical = false
        % true: strongly stretched, so that the canvas needs a size limit
        IsStretched (1, 1) logical = false
    end

    methods (Abstract)
        % Surface position of viewing rays.
        %
        % Inputs
        %   rays - 3-by-P viewing rays, not normalized
        %
        % Outputs
        %   a, b - 1-by-P positions, NaN where the surface does not show the ray
        [a, b] = toSurface(obj, rays)

        % Viewing rays of surface positions, in the separable form
        % [sx * cy, sy, cx * cy + cz].
        %
        % Inputs
        %   a, b   - Row and column of positions; transverse projections: column and row
        %   useGPU - true: compute round projections on the GPU
        %
        % Outputs
        %   sx, cx  - Factors that depend on a
        %   cy, sy  - Factors that depend on b
        %   cz      - Additional depth
        %   visible - Single mask, or [] if all rays are visible
        [sx, cx, cy, sy, cz, visible] = toRays(obj, a, b, useGPU)
    end

    methods (Abstract, Access = protected)
        % View and limits of the canvas.
        %
        % Inputs
        %   rig       - CameraRig object
        %   reference - Reference image
        %   options   - RenderOptions object
        %
        % Outputs
        %   layout - Struct, see emptyLayout
        layout = arrange(obj, rig, reference, options)
    end

    methods
        function canvas = createCanvas(obj, rig, reference, options)
            %CREATECANVAS Canvas that shows all images of a rotating camera.
            %
            % Syntax
            %   canvas = obj.createCanvas(rig, reference, options)
            %
            % Inputs
            %   rig       - CameraRig object.
            %   reference - Reference image.
            %   options   - RenderOptions object.
            %
            % Outputs
            %   canvas - Canvas object.

            arguments
                obj (1, 1)
                rig (1, 1) autopanostitch.rendering.CameraRig
                reference (1, 1) double {mustBeInteger, mustBePositive}
                options (1, 1) autopanostitch.rendering.RenderOptions
            end

            layout = obj.arrange(rig, reference, options);
            limits = layout.Limits;
            if obj.IsTransposed, limits = fliplr(limits); end
            cameras = layout.Rig.Cameras;
            toImage = zeros(3, 3, numel(cameras));

            for i = 1:numel(cameras)
                toImage(:, :, i) = cameras(i).K * cameras(i).R * layout.View';
            end

            canvas = autopanostitch.rendering.Canvas(obj, ...
                Size = max(1, ceil(options.Resolution * fliplr(limits(2, :) - limits(1, :)))), ...
                Origin = limits(1, :), Scale = options.Resolution * [1 1], ToImage = toImage, ...
                ImageSizes = rig.ImageSizes, AnglePower = options.AnglePower, ...
                Period = layout.Period, EdgePad = layout.EdgePad);
        end

        function [M, origin] = imageFrame(~, M, origin, imageSize)
            %IMAGEFRAME Move the origin of the formulas for one image, if it is needed.
            %
            % Syntax
            %   [M, origin] = obj.imageFrame(M, origin, imageSize)
            %
            % Inputs
            %   M         - 3-by-3 matrix from rays to image positions.
            %   origin    - Surface position of the first canvas pixel.
            %   imageSize - [height width channels].
            %
            % Outputs
            %   M, origin - Unchanged for rotating cameras, see FlatScan.

            arguments
                ~
                M (3, 3) double
                origin (1, 2) double
                imageSize (1, 3) double %#ok<INUSA>
            end
        end
    end

    methods (Static)
        function names = names()
            %NAMES Names of all panorama projections.
            %
            % Syntax
            %   names = obj.names()
            %
            % Outputs
            %   names - 1-by-P string array with the values that the setting
            %           Panorama.Projection accepts, except "auto" and "all". They are also the
            %           fields of Panorama.Pictures and the start of the file names.

            names = ["planar", "cylindrical", "spherical", "equirectangular", "stereographic", ...
                "mercator", "vedutismo", "fisheye", "orthographic", ...
                "transverseCylindrical", "transverseSpherical", "transverseMercator", "transverseVedutismo", ...
                "circularFisheye", "stereographicDown", "littlePlanet", "cubeFace", "fullSphere"];
        end

        function projection = create(name)
            %CREATE Projection for a name of the setting Panorama.Projection.
            %
            % Syntax
            %   projection = Projection.create(name)
            %
            % Inputs
            %   name - One of Projection.names. Second names, such as
            %          "equirectangular" for "spherical", give the same object.
            %
            % Outputs
            %   projection - Object of a subclass; Name is its first name.

            arguments
                name (1, 1) string
            end

            isTransverse = startsWith(name, "transverse", 'IgnoreCase', true);

            switch lower(name)
                case {"planar", "perspective", "cubeface"}, projection = autopanostitch.projections.Planar();
                case {"cylindrical", "transversecylindrical"}, projection = autopanostitch.projections.Cylindrical(isTransverse);
                case {"spherical", "equirectangular", "fullsphere", "transversespherical"}
                    projection = autopanostitch.projections.Spherical(isTransverse);
                case {"mercator", "transversemercator"}, projection = autopanostitch.projections.Mercator(isTransverse);
                case {"vedutismo", "transversevedutismo"}, projection = autopanostitch.projections.Vedutismo(isTransverse);
                case "stereographic", projection = autopanostitch.projections.Stereographic();
                case {"stereographicdown", "littleplanet"}, projection = autopanostitch.projections.StereographicDown();
                case {"fisheye", "circularfisheye"}, projection = autopanostitch.projections.Fisheye();
                case "orthographic", projection = autopanostitch.projections.Orthographic();
                otherwise, error('autopanostitch:Projection:Name', 'Unknown projection: %s', name);
            end
        end

        function [projection, message] = choose(rig)
            %CHOOSE Projection that suits the angles covered by the images.
            %
            % Syntax
            %   [projection, message] = Projection.choose(rig)
            %
            % Description
            %   Planar up to 45 degrees from the center in every direction, where a plane
            %   stretches the scene twofold; otherwise cylindrical, or spherical if the
            %   images reach more than 45 degrees above or below the horizon.
            %
            % Inputs
            %   rig - CameraRig object.
            %
            % Outputs
            %   projection - Projection object.
            %   message    - Text with the choice and the covered angles.

            arguments
                rig (1, 1) autopanostitch.rendering.CameraRig
            end

            % Bounds must not wrap at +/-180 deg
            [thetaMin, thetaMax, phiMin, phiMax] = rig.withSeamInGap().angularBounds();
            name = "spherical";
            if max(abs([phiMin, phiMax])) <= pi / 4, name = "cylindrical"; end

            if thetaMax - thetaMin < pi
                q = rig.centeredView(eye(3)) * reshape(rig.rays(), 3, []);

                % Within 45 deg of the view direction: |x| <= z and |y| <= z
                if all(max(abs(q(1:2, :)), [], 1) <= q(3, :)), name = "planar"; end
            end

            projection = autopanostitch.projections.Projection.create(name);
            message = sprintf('Automatic projection: %s (the images cover %.0f x %.0f deg)\n', name, ...
                rad2deg(thetaMax - thetaMin), rad2deg(phiMax - phiMin));
        end
    end

    methods (Access = protected)
        function layout = emptyLayout(~, rig)
            %EMPTYLAYOUT Layout with default values.
            %
            % Syntax
            %   layout = obj.emptyLayout(rig)
            %
            % Inputs
            %   rig - CameraRig object.
            %
            % Outputs
            %   layout - Struct with the fields
            %              Rig     - cameras, possibly turned
            %              View    - 3-by-3 rotation from their world to the view
            %              Limits  - [aMin bMin; aMax bMax] on the surface
            %              Period  - canvas pixels of a full turn, Inf: no wrap-around
            %              EdgePad - border pixels that don't shrink with the panorama.

            arguments
                ~
                rig (1, 1) autopanostitch.rendering.CameraRig
            end

            layout = struct('Rig', rig, 'View', eye(3), 'Limits', zeros(2), 'Period', Inf, 'EdgePad', 0);
        end

        function limits = surfaceLimits(obj, rays, view, largest, hiddenPart)
            %SURFACELIMITS Bounds of the images on the surface.
            %
            % Syntax
            %   limits = obj.surfaceLimits(rays, view, largest, hiddenPart)
            %
            % Description
            %   Warns when more than 1% of the sample points are not shown. Points that the
            %   surface cannot show do not count for the bounds.
            %
            % Inputs
            %   rays       - 3-by-P-by-N world directions.
            %   view       - 3-by-3 rotation from the world to the view.
            %   largest    - [a b] largest coordinates that are shown.
            %   hiddenPart - Text for the warning about hidden parts.
            %
            % Outputs
            %   limits - [aMin bMin; aMax bMax].

            arguments
                obj (1, 1)
                rays (3, :, :) double
                view (3, 3) double
                largest (1, 2) double {mustBePositive}
                hiddenPart (1, :) char
            end

            [a, b] = obj.toSurface(view * reshape(rays, 3, []));
            shown = abs(a) <= largest(1) & abs(b) <= largest(2);
            if mean(shown) < 0.99, obj.warnHidden(hiddenPart); end

            % Hidden points are NaN, which min and max would replace by the limit
            visible = isfinite(a) & isfinite(b);
            a = a(visible); b = b(visible);

            % An image that crosses a limit reaches the edge of the canvas
            a = max(min(a, largest(1)), -largest(1)); b = max(min(b, largest(2)), -largest(2));
            limits = [min(a), min(b); max(a), max(b)];
            if isempty(limits) || ~all(limits(1, :) < limits(2, :)), limits = [-largest; largest]; end % nothing visible
        end

        function warnHidden(obj, hiddenPart)
            %WARNHIDDEN Warn that the projection leaves parts of the images out.
            %
            % Syntax
            %   obj.warnHidden(hiddenPart)
            %
            % Inputs
            %   hiddenPart - Description of the parts.

            arguments
                obj (1, 1)
                hiddenPart (1, :) char
            end

            warning('autopanostitch:Projection:PartsHidden', ...
                'The %s projection does not show parts of the images (%s).', obj.Name, hiddenPart);
        end
    end
end

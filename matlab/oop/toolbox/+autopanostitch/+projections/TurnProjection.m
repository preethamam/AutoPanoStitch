classdef (Abstract) TurnProjection < autopanostitch.projections.Projection
    %TURNPROJECTION Surfaces around the vertical axis, up to a full turn wide.
    %
    % Description
    %   The first coordinate is the azimuth. Subclasses set the vertical range.
    %
    % See also: autopanostitch.projections.Projection

    methods (Abstract, Access = protected)
        % Range of the images on the surface.
        %
        % Inputs
        %   rig - CameraRig object
        %
        % Outputs
        %   thetaMin, thetaMax - Azimuth range in radians
        %   low, high          - Range of the second coordinate
        [thetaMin, thetaMax, low, high] = turnBounds(obj, rig)
    end

    methods (Access = protected)
        function obj = named(obj, name, isTransverse)
            %NAMED Set the name of the upright or transverse version.
            %
            % Syntax
            %   obj = obj.named(name, isTransverse)
            %
            % Inputs
            %   name         - Name of the upright version, starting with a capital.
            %   isTransverse - true: the axis of the surface is horizontal.
            %
            % Outputs
            %   obj - Projection with Name and IsTransposed.

            arguments
                obj (1, 1)
                name (1, 1) string
                isTransverse (1, 1) logical
            end

            obj.IsTransposed = isTransverse;
            obj.Name = lower(extractBefore(name, 2)) + extractAfter(name, 1);
            if isTransverse, obj.Name = "transverse" + name; end
        end

        function layout = arrange(obj, rig, ~, options)
            %ARRANGE Turned cameras and limits of a canvas that can wrap around.
            %
            % Syntax
            %   layout = obj.arrange(rig, reference, options)
            %
            % Inputs
            %   rig       - CameraRig object.
            %   reference - Reference image; not used here.
            %   options   - RenderOptions object.
            %
            % Outputs
            %   layout - Struct, see emptyLayout.

            arguments
                obj (1, 1)
                rig (1, 1) autopanostitch.rendering.CameraRig
                ~
                options (1, 1) autopanostitch.rendering.RenderOptions
            end

            layout = obj.emptyLayout(rig);

            if obj.IsTransposed
                % The axis of the surface is horizontal: swap right and down
                rig = rig.turnedBy([0 1 0; 1 0 0; 0 0 1] * rig.viewToward(0));
            end

            % Cut wrap-around canvases inside an empty azimuth gap, not through an image
            layout.Rig = rig.withSeamInGap();
            [thetaMin, thetaMax, low, high] = obj.turnBounds(layout.Rig);

            % Margins; the azimuth never covers more than a full turn
            mid = (thetaMin + thetaMax) / 2;
            span = min((thetaMax - thetaMin) * (1 + 2 * options.Margin), 2 * pi);
            pad = options.Margin * (high - low);
            layout.Limits = [mid - span / 2, low - pad; mid + span / 2, high + pad];
            layout.Period = 2 * pi * options.Resolution;
        end

        function [low, high] = limitRange(obj, low, high, largest, degrees)
            %LIMITRANGE Limit the second coordinate and warn if that hides something.
            %
            % Syntax
            %   [low, high] = obj.limitRange(low, high, largest, degrees)
            %
            % Inputs
            %   low, high - Range of the images.
            %   largest   - Largest coordinate that is shown.
            %   degrees   - The same limit in degrees, for the warning.
            %
            % Outputs
            %   low, high - Limited range.

            arguments
                obj (1, 1)
                low (1, 1) double
                high (1, 1) double
                largest (1, 1) double {mustBePositive}
                degrees (1, 1) double
            end

            if max(abs([low, high])) <= largest, return, end
            side = 'above or below the horizon';
            if obj.IsTransposed, side = 'left or right'; end
            obj.warnHidden(sprintf('more than %d deg %s', degrees, side));
            low = max(min(low, largest), -largest); high = max(min(high, largest), -largest);
            if low >= high, low = -largest; high = largest; end % nothing visible
        end
    end
end

classdef FlatScan < autopanostitch.projections.Planar
    %FLATSCAN Common plane of a flat scan, which looks the same in every projection.
    %
    % Syntax
    %   projection = autopanostitch.projections.FlatScan()
    %
    % Description
    %   The images have homographies to the plane instead of rotations.
    %
    % See also: autopanostitch.projections.Projection

    methods
        function obj = FlatScan()
            obj.IsStretched = false;
        end

        function canvas = createCanvas(obj, rig, ~, ~)
            %CREATECANVAS Canvas that shows all images of a flat scan.
            %
            % Syntax
            %   canvas = obj.createCanvas(rig, reference, options)
            %
            % Inputs
            %   rig                - CameraRig object with cameras that have a
            %                        PlaneHomography.
            %   reference, options - Not used here.
            %
            % Outputs
            %   canvas - Canvas object.

            arguments
                obj (1, 1)
                rig (1, 1) autopanostitch.rendering.CameraRig
                ~
                ~
            end

            N = numel(rig.Cameras);
            corners = zeros(3, 4, N); toImage = zeros(3, 3, N);

            for i = 1:N
                H = rig.Cameras(i).PlaneHomography;
                h = rig.ImageSizes(i, 1); w = rig.ImageSizes(i, 2);
                corners(:, :, i) = H * [1 w w 1; 1 1 h h; 1 1 1 1];
                side = sign(H(3, :) * [w / 2; h / 2; 1]); % side of the image center
                toImage(:, :, i) = side * (H \ eye(3));
            end

            corners = corners(1:2, :) ./ corners(3, :);
            corners = corners(:, all(isfinite(corners), 1));
            low = min(corners, [], 2)';
            extent = max(corners, [], 2)' - low;
            siz = max(1, round(fliplr(extent)));
            canvas = autopanostitch.rendering.Canvas(obj, Size = siz, Origin = low, Scale = fliplr(siz) ./ extent, ...
                ToImage = toImage, ImageSizes = rig.ImageSizes);
        end

        function [M, origin] = imageFrame(~, M, origin, imageSize)
            %IMAGEFRAME Move the origin of the formulas to the image center.
            %
            % Syntax
            %   [M, origin] = obj.imageFrame(M, origin, imageSize)
            %
            % Inputs
            %   M         - 3-by-3 matrix from plane to image positions.
            %   origin    - Plane position of the first canvas pixel.
            %   imageSize - [height width channels].
            %
            % Outputs
            %   M      - Matrix for positions relative to the image center.
            %   origin - Position of the first canvas pixel relative to the image center.

            arguments
                ~
                M (3, 3) double
                origin (1, 2) double
                imageSize (1, 3) double
            end

            % They keep the digits that single precision would lose on large canvases.
            % The center must not depend on the tile: tiles have to agree at their borders.
            center = M \ [imageSize(2) / 2; imageSize(1) / 2; 1];
            center = center(1:2) / center(3);
            M = M * [1, 0, center(1); 0, 1, center(2); 0, 0, 1];
            M = M / abs(M(3, 3));
            origin = origin - center';
        end
    end
end

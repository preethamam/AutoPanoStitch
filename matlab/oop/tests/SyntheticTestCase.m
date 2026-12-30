classdef (Abstract) SyntheticTestCase < matlab.unittest.TestCase
    %SYNTHETICTESTCASE Base class of the tests: path and artificial image data.
    %
    % Description
    %   The tests need no image sets and write only to temporary folders.

    methods (TestClassSetup)
        function addToolbox(testCase)
            % The classes and MEX functions are on the path during the tests
            toolbox = fullfile(fileparts(fileparts(mfilename('fullpath'))), 'toolbox');
            testCase.applyFixture(matlab.unittest.fixtures.PathFixture( ...
                {toolbox, fullfile(toolbox, 'derived'), fullfile(toolbox, 'examples')}));
        end
    end

    methods (Static)
        function openPool()
            %OPENPOOL Start two workers, unless a pool is open already.
            %
            % Syntax
            %   obj.openPool()

            if isempty(gcp('nocreate')), parpool('Processes', 2); end
        end

        function [cameras, sizes, keypoints, links] = rotatingScene(angles, focal, imageSize, noise)
            %ROTATINGSCENE Matched points of a rotating camera with known parameters.
            %
            % Syntax
            %   [cameras, sizes, keypoints, links] = obj.rotatingScene(angles, focal, imageSize, noise)
            %
            % Inputs
            %   angles    - 1-by-N horizontal camera angles in degrees.
            %   focal     - Focal length in pixels.
            %   imageSize - [height width] of the images.
            %   noise     - Standard deviation of the point error in pixels (default 0).
            %
            % Outputs
            %   cameras   - 1-by-N true Camera objects.
            %   sizes     - N-by-3 array [height width channels].
            %   keypoints - 1-by-N cell array of points [x y].
            %   links     - ImagePair array.

            arguments
                angles (1, :) double
                focal (1, 1) double {mustBePositive}
                imageSize (1, 2) double {mustBePositive}
                noise (1, 1) double {mustBeNonnegative} = 0
            end

            N = numel(angles);
            sizes = repmat([imageSize, 3], N, 1);
            cameras = arrayfun(@(a) autopanostitch.rendering.Camera(focal, imageSize(2) / 2, imageSize(1) / 2, ...
                [cosd(a), 0, -sind(a); 0, 1, 0; sind(a), 0, cosd(a)]), angles);

            % Points on a sphere around the camera
            azimuth = deg2rad(min(angles) - 40 + (max(angles) - min(angles) + 80) * rand(1, 400 * N));
            height = 0.8 * rand(1, 400 * N) - 0.4;
            rays = [sin(azimuth); height; cos(azimuth)];
            keypoints = cell(1, N); seen = zeros(N, size(rays, 2));

            for i = 1:N
                p = cameras(i).K * cameras(i).R * rays;
                x = p(1:2, :) ./ p(3, :);
                visible = p(3, :) > 0 & all(x >= 1 & x <= imageSize([2 1])', 1);
                seen(i, visible) = 1:nnz(visible);
                keypoints{i} = x(:, visible)' + noise * randn(nnz(visible), 2);
            end

            [i, j] = autopanostitch.matching.ImagePair.allPairs(N);
            matches = arrayfun(@(a, b) [seen(a, seen(a, :) & seen(b, :)); seen(b, seen(a, :) & seen(b, :))]', ...
                i, j, 'UniformOutput', false);
            linked = cellfun(@(m) size(m, 1) >= 20, matches);
            links = autopanostitch.matching.ImagePair.fromLists(i(linked), j(linked), matches(linked));

            for k = 1:numel(links)
                a = cameras(links(k).I); b = cameras(links(k).J);
                links(k).H = a.K * a.R * b.R' / b.K;
            end
        end

        function [truth, start, links] = gridScene(motion, columns, rows, noise)
            %GRIDSCENE Matched points of a grid of images, each linked to its neighbors.
            %
            % Syntax
            %   [truth, start, links] = obj.gridScene(motion, columns, rows, noise)
            %
            % Description
            %   The points are made for each link on its own, so that a scene with thousands of
            %   images takes only seconds. 40 columns of rotating cameras close the full turn.
            %
            % Inputs
            %   motion  - 'rotating': camera that turns to all sides. The others move along a plane,
            %             and every image differs a little: 'translation' only in its place, 'planar'
            %             in rotation and scale, 'planarSkew' in skew and 'planarPerspective' in tilt.
            %   columns - Images per row.
            %   rows    - Rows of images.
            %   noise   - Standard deviation of the point error in pixels (default 0).
            %
            % Outputs
            %   truth - Struct with the fields sizes (N-by-3), f (1-by-N) and R (3-by-3-by-N) of
            %           the cameras, and G (3-by-3-by-N), the homographies to the first image.
            %   start - The same with errors, as start values.
            %   links - Struct array with the fields i, j, Ui, Uj (M-by-2 matched points).

            arguments
                motion {mustBeMember(motion, {'rotating', 'translation', 'planar', 'planarSkew', 'planarPerspective'})}
                columns (1, 1) double {mustBeInteger, mustBePositive}
                rows (1, 1) double {mustBeInteger, mustBePositive}
                noise (1, 1) double {mustBeNonnegative} = 0
            end

            N = columns * rows; imageSize = [600 800];
            [column, row] = ndgrid(0:columns - 1, 0:rows - 1);
            truth = struct('sizes', repmat([imageSize, 3], N, 1), 'f', repmat(2000, 1, N), ...
                'R', zeros(3, 3, N), 'G', zeros(3, 3, N));
            start = truth;
            start.f = truth.f .* (1 + 0.02 * (2 * rand(1, N) - 1));
            K = [2000 0 400; 0 2000 300; 0 0 1];

            for k = 1:N
                pan = 9 * column(k); tilt = 3 * (row(k) - (rows - 1) / 2);
                truth.R(:, :, k) = [1 0 0; 0 cosd(tilt) -sind(tilt); 0 sind(tilt) cosd(tilt)] * ...
                    [cosd(pan) 0 -sind(pan); 0 1 0; sind(pan) 0 cosd(pan)];
                w = 0.005 * (2 * rand(3, 1) - 1); % radians
                start.R(:, :, k) = expm([0 -w(3) w(2); w(3) 0 -w(1); -w(2) w(1) 0]) * truth.R(:, :, k);
                change = (2 * rand(3) - 1) .* [0.02 0.02 5; 0.02 0.02 5; 1e-5 1e-5 0];
                if ~strcmp(motion, 'planarPerspective'), change(3, :) = 0; end
                if strcmp(motion, 'planar'), change(1:2, 2) = [-change(2, 1); change(1, 1)]; end
                if strcmp(motion, 'translation'), change(1:2, 1:2) = 0; end
                truth.G(:, :, k) = [1 0 300 * column(k); 0 1 220 * row(k); 0 0 1] * (eye(3) + (k > 1) * change);
                start.G(:, :, k) = truth.G(:, :, k) + (k > 1) * [zeros(2), 4 * rand(2, 1) - 2; 0 0 0];
            end

            links = repmat(struct('i', 0, 'j', 0, 'Ui', [], 'Uj', []), 1, 3 * N); made = 0;
            isClosed = strcmp(motion, 'rotating') && columns == 40;

            for step = [1 0; 0 1; 1 1]'

                for i = 1:N
                    c = column(i) + step(1); r = row(i) + step(2);
                    if isClosed, c = mod(c, columns); end
                    if c >= columns || r >= rows, continue, end
                    j = 1 + c + columns * r;

                    if strcmp(motion, 'rotating')
                        H = K * truth.R(:, :, i) * truth.R(:, :, j)' / K;
                    else
                        H = truth.G(:, :, i) \ truth.G(:, :, j);
                    end

                    Uj = [799 599] .* rand(150, 2) + 1;
                    p = [Uj, ones(150, 1)] * H';
                    Ui = p(:, 1:2) ./ p(:, 3);
                    both = p(:, 3) > 0 & all(Ui >= 1 & Ui <= [800 600], 2);
                    if nnz(both) < 8, continue, end
                    Ui = Ui(both, :) + noise * randn(nnz(both), 2);
                    Uj = Uj(both, :) + noise * randn(nnz(both), 2);
                    made = made + 1;
                    links(made) = struct('i', i, 'j', j, 'Ui', Ui, 'Uj', Uj);
                end

            end

            links = links(1:made);

        end

        function images = imagesFrom(keypoints, descriptors, imageSize)
            %IMAGESFROM Gray images with given features.
            %
            % Syntax
            %   images = obj.imagesFrom(keypoints, descriptors, imageSize)
            %
            % Inputs
            %   keypoints   - 1-by-N cell array of points [x y].
            %   descriptors - 1-by-N cell array of descriptors.
            %   imageSize   - [height width] of the images.
            %
            % Outputs
            %   images - 1-by-N Image array.

            images = repmat(autopanostitch.images.Image(), 1, numel(keypoints));

            for k = 1:numel(images)
                images(k).Pixels = zeros([imageSize, 3], 'uint8');
                images(k).Size = [imageSize, 3];
                images(k).Keypoints = keypoints{k};
                images(k).Descriptors = descriptors{k};
            end
        end

        function pictures = smoothPictures(N, imageSize)
            %SMOOTHPICTURES Color images with smooth random content.
            %
            % Syntax
            %   pictures = obj.smoothPictures(N, imageSize)
            %
            % Inputs
            %   N         - Number of images.
            %   imageSize - [height width].
            %
            % Outputs
            %   pictures - 1-by-N cell array of uint8 images.

            pictures = arrayfun(@(~) imresize(uint8(60 + 130 * rand(20, 27, 3)), imageSize), 1:N, 'UniformOutput', false);
        end

        function settings = quietSettings()
            %QUIETSETTINGS Default settings that save and show nothing.
            %
            % Syntax
            %   settings = obj.quietSettings()
            %
            % Outputs
            %   settings - Settings object.

            settings = autopanostitch.Settings();
            settings.Output.Save = false;
            settings.Files.WriteLog = false;
        end
    end
end

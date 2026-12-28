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

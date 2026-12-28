classdef PanoramaWriterTest < RenderingTestCase
    %PANORAMAWRITERTEST Tests of the annotations, the crop and the files.

    properties
        Settings
    end

    properties (TestParameter)
        format = {'jpg', 'png', 'tif'}
        color = struct('black', 0, 'white', 255)
    end

    methods (TestMethodSetup)
        function useTemporaryFolder(testCase)
            % Save nothing outside a temporary folder
            testCase.Settings = autopanostitch.Settings();
            testCase.Settings.Files.SaveFolder = fullfile(testCase.applyFixture( ...
                matlab.unittest.fixtures.TemporaryFolderFixture).Folder, 'results');
        end
    end

    methods (Test)
        function testAnnotations(testCase)
            % Outlines and numbers are drawn, and the rest of the panorama is kept
            testCase.Options.Resolution = 500;
            result = testCase.render('cylindrical');
            annotated = autopanostitch.output.PanoramaWriter(testCase.Settings).annotate(result);
            changed = mean(any(result.panorama ~= annotated, 3), 'all');
            testCase.verifySize(annotated, size(result.panorama));
            testCase.verifyGreaterThan(changed, 0.01);
            testCase.verifyLessThan(changed, 0.3);
        end

        function testOutlinesFollowBorder(testCase)
            % The outline is made of the pixels of a warped image that are at most the line
            % width away from a pixel outside, also at the ends of a full turn
            testCase.Cameras = testCase.rotatingScene(0:40:320, 500, [300 400]);
            testCase.Pictures = testCase.smoothPictures(9, [300 400]); % no channel reaches 255
            testCase.Options.Resolution = 150;
            testCase.Settings.Output.ImageNumbers = false;
            writer = autopanostitch.output.PanoramaWriter(testCase.Settings);
            width = 2; % of small images
            [dx, dy] = meshgrid(-width:width);
            near = [dx(:), dy(:)]; near = near(hypot(dx(:), dy(:)) <= width, :);
            testCase.applyFixture(matlab.unittest.fixtures.SuppressedWarningsFixture( ...
                'autopanostitch:Projection:PartsHidden'));

            for name = ["spherical", "cylindrical", "fisheye", "orthographic", "transverseCylindrical"]
                result = testCase.render(name);
                annotated = writer.annotate(result);
                x = result.crop(3) - width:result.crop(4) + width; y = result.crop(1) - width:result.crop(2) + width;
                [H, W, ~] = size(annotated);
                expected = false(H, W);

                for i = 1:9
                    [~, weight] = result.canvas.warp([], i, x, y, UseGPU = result.useGPU);
                    inside = gather(weight > 0);
                    rows = width + (1:H); cols = width + (1:W);
                    ends = false(H, W);
                    for k = 1:size(near, 1), ends = ends | ~inside(rows + near(k, 2), cols + near(k, 1)); end
                    expected = expected | (inside(rows, cols) & ends);
                end

                testCase.verifyEqual(any(annotated == 255, 3), expected, name);
                kept = ~repmat(expected, 1, 1, 3);
                testCase.verifyEqual(annotated(kept), result.panorama(kept), name);
            end
        end

        function testOutlineWidth(testCase)
            % The outlines grow with the panorama, also in projections without stretch
            testCase.Settings.Output.ImageNumbers = false;

            for resolution = [300 2400]
                testCase.Options.Resolution = resolution;
                result = testCase.render('cylindrical');
                annotated = autopanostitch.output.PanoramaWriter(testCase.Settings).annotate(result);
                [H, W, ~] = size(annotated);
                row = any(annotated(round(H / 2), :, :) == 255, 3); % starts with the left edge of an image
                testCase.verifyEqual(find(~row, 1) - 1, round(2 * max(1, sqrt(H * W) / 1100)));
            end
        end

        function testCrop(testCase, color)
            % The crop is the largest rectangle without canvas pixels
            picture = repmat(uint8(color), 200, 300, 3);
            picture(41:160, 61:260, :) = 120;
            colors = dictionary([0 255], ["black", "white"]);
            testCase.Settings.Panorama.CanvasColor = colors(color);
            cropped = autopanostitch.output.PanoramaWriter(testCase.Settings).crop(picture);
            testCase.verifyGreaterThanOrEqual(size(cropped, 1:2), [116 196]);
            testCase.verifyTrue(all(cropped == 120, 'all'));
        end

        function testSave(testCase, format)
            % The panorama, its annotated and its cropped copy are saved
            testCase.Settings.Output.Format = format;
            testCase.Settings.Output.Crop = true;
            picture = testCase.Pictures{1};
            writer = autopanostitch.output.PanoramaWriter(testCase.Settings);
            files = writer.save(picture, picture, "planar", "_rotating_1_1_Test");
            wait(backgroundPool().FevalQueue.RunningFutures); wait(backgroundPool().FevalQueue.QueuedFutures);
            [~, names, extensions] = fileparts(string(files));
            testCase.verifyEqual(sort(reshape(names + extensions, 1, [])), ...
                "planar" + ["_annotated", "_cropped", ""] + "_rotating_1_1_Test." + format);
            saved = imread(fullfile(testCase.Settings.Files.SaveFolder, "planar_rotating_1_1_Test." + format));
            testCase.verifyLessThan(mean(abs(double(saved) - double(picture)), 'all'), 2);
            writer.copyFiles(files, "planar", "cubeFace");
            testCase.verifyTrue(isfile(fullfile(testCase.Settings.Files.SaveFolder, "cubeFace_rotating_1_1_Test." + format)));
        end

        function testParallelJpeg(testCase)
            % The strips of very large pictures join to a valid file
            folder = testCase.applyFixture(matlab.unittest.fixtures.TemporaryFolderFixture).Folder;
            file = fullfile(folder, 'large.jpg');
            image = imresize(uint8(255 * rand(40, 60, 3)), [7000 6000]);
            autopanostitch.output.JpegWriter.write(image, file, 95);
            testCase.verifyLessThan(mean(abs(double(imread(file)) - double(image)), 'all'), 2);
        end
    end
end

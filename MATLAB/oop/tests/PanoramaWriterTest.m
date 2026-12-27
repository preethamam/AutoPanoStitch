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
            annotated = autopanostitch.PanoramaWriter(testCase.Settings).annotate(result);
            changed = mean(any(result.panorama ~= annotated, 3), 'all');
            testCase.verifySize(annotated, size(result.panorama));
            testCase.verifyGreaterThan(changed, 0.01);
            testCase.verifyLessThan(changed, 0.3);
        end

        function testCrop(testCase, color)
            % The crop is the largest rectangle without canvas pixels
            picture = repmat(uint8(color), 200, 300, 3);
            picture(41:160, 61:260, :) = 120;
            colors = dictionary([0 255], ["black", "white"]);
            testCase.Settings.Panorama.CanvasColor = colors(color);
            cropped = autopanostitch.PanoramaWriter(testCase.Settings).crop(picture);
            testCase.verifyGreaterThanOrEqual(size(cropped, 1:2), [116 196]);
            testCase.verifyTrue(all(cropped == 120, 'all'));
        end

        function testSave(testCase, format)
            % The panorama, its annotated and its cropped copy are saved
            testCase.Settings.Output.Format = format;
            testCase.Settings.Output.Crop = true;
            picture = testCase.Pictures{1};
            writer = autopanostitch.PanoramaWriter(testCase.Settings);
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
            autopanostitch.internal.JpegWriter.write(image, file, 95);
            testCase.verifyLessThan(mean(abs(double(imread(file)) - double(image)), 'all'), 2);
        end
    end
end

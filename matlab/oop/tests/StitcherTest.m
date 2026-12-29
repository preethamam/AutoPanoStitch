classdef StitcherTest < SyntheticTestCase
    %STITCHERTEST Tests of whole image sets, from the files to the panorama.

    properties
        Folder
        Settings
        Scene
    end

    methods (TestClassSetup)
        function startWorkers(testCase)
            % A small pool starts much faster than one with all workers
            testCase.openPool();
        end
    end

    methods (TestMethodSetup)
        function prepare(testCase)
            % Settings that save to a temporary folder
            testCase.Folder = testCase.applyFixture(matlab.unittest.fixtures.TemporaryFolderFixture).Folder;
            testCase.Settings = autopanostitch.Settings();
            testCase.Settings.Files.SaveFolder = fullfile(testCase.Folder, 'results');
            testCase.Settings.Parallel.NumWorkers = 2;
            testCase.Settings.Matching.Pairwise = ~ispc; % global matching is compiled for Windows
            testCase.Scene = im2gray(imread('hallway.jpg'));
        end
    end

    methods (Test)
        function testRotatingCamera(testCase)
            % Five views of a rotating camera become one panorama
            focal = 900;
            folder = testCase.rotatingSet('Rotating', focal); %#ok<NASGU> used by evalc
            stitcher = autopanostitch.Stitcher(testCase.Settings); %#ok<NASGU> used by evalc
            [~, panorama] = evalc('stitcher.stitch(folder)');
            testCase.verifyNumElements(panorama, 1);
            testCase.verifyEqual(panorama.ImageIndices, 1:5);
            testCase.verifyFalse(panorama.IsPlanar);
            testCase.verifyEqual(median([panorama.Cameras.F]), focal, 'RelTol', 0.03);
            testCase.verifyNotEmpty(dir(fullfile(testCase.Folder, 'results', '*Rotating*')));
        end

        function testProjections(testCase)
            % Several projections, second names and the original image size
            testCase.Settings.Panorama.Projection = ["planar", "cylindrical", "cubeFace"];
            testCase.Settings.Panorama.FullSize = true;
            testCase.Settings.Images.MaxWidth = 500;
            folder = testCase.rotatingSet('Several', 900); %#ok<NASGU> used by evalc
            stitcher = autopanostitch.Stitcher(testCase.Settings); %#ok<NASGU> used by evalc
            [~, panorama] = evalc('stitcher.stitch(folder, 3)');
            testCase.verifyEqual(sort(string(fieldnames(panorama.Pictures)))', ["cubeFace", "cylindrical", "planar"]);
            testCase.verifyGreaterThan(size(panorama.Pictures.cylindrical.panorama, 1), 450);
            testCase.verifyTrue(isfile(fullfile(testCase.Folder, 'results', 'cubeFace_rotating_3_1_Several.jpg')));
        end

        function testFlatScan(testCase)
            % Four shifted views of a picture, stitched as a flat scan
            testCase.Settings.Panorama.CameraMotion = 'planar';
            views = arrayfun(@(x) [1 0 -x; 0 1 -700; 0 0 1], 300 + 250 * (0:3), 'UniformOutput', false);
            folder = testCase.writeViews('Flat', views); %#ok<NASGU> used by evalc
            stitcher = autopanostitch.Stitcher(testCase.Settings); %#ok<NASGU> used by evalc
            [~, panorama] = evalc('stitcher.stitch(folder)');
            testCase.verifyNumElements(panorama, 1);
            testCase.verifyTrue(panorama.IsPlanar);

            % The panorama shows the picture again
            picture = struct2cell(panorama.Pictures); picture = rgb2gray(picture{1}.panorama);
            testCase.verifyEqual(size(picture), [480, 640 + 750], 'AbsTol', 6);
            part = testCase.Scene(701:1180, 301:1690);
            testCase.verifyGreaterThan(corr2(imresize(picture, size(part)), part), 0.9);
        end

        function testPoolSettings(testCase)
            % Without an open pool, stitch starts the one of the settings
            delete(gcp('nocreate'));
            testCase.addTeardown(@() testCase.openPool());
            testCase.addTeardown(@() delete(gcp('nocreate')));
            testCase.Settings.Parallel.NumWorkers = 1;
            folder = testCase.rotatingSet('Pool', 900); %#ok<NASGU> used by evalc
            stitcher = autopanostitch.Stitcher(testCase.Settings); %#ok<NASGU> used by evalc
            [~, panorama] = evalc('stitcher.stitch(folder)');
            testCase.verifyNumElements(panorama, 1);
            testCase.verifyEqual(gcp('nocreate').NumWorkers, 1);
        end
        function testManySets(testCase)
            % A set that fails does not stop the others, one by one and at the same time.
            % Both ways, and any number of workers, give the same panoramas
            folders = [testCase.rotatingSet('First', 900), testCase.writeViews('Empty', {}), ...
                testCase.rotatingSet('Second', 1100)]; %#ok<NASGU> used by evalc
            testCase.Settings.Matching.Pairwise = true;
            testCase.Settings.Matching.Method = 'Exhaustive';
            testCase.Settings.Output.Format = 'png';
            testCase.Settings.Output.ImageNumbers = false;
            pictures = cell(2, 2);

            for run = 1:2
                testCase.Settings.Parallel.ImageSets = run;
                testCase.Settings.Files.SaveFolder = fullfile(testCase.Folder, "results" + run);
                logFolder = testCase.Settings.Files.SaveFolder;
                if run == 2, logFolder = fullfile(testCase.Folder, "log"); testCase.Settings.Files.LogFolder = logFolder; end
                stitcher = autopanostitch.Stitcher(testCase.Settings); %#ok<NASGU> used by evalc
                [text, failed] = evalc('stitcher.stitchAll(folders)');
                testCase.verifyEqual(failed, 2);
                testCase.verifySubstring(text, 'image set 2');
                testCase.verifyTrue(isfile(fullfile(logFolder, 'log.txt')));

                for k = 1:2
                    file = dir(fullfile(testCase.Settings.Files.SaveFolder, "*_rotating_" + (2 * k - 1) + "_1_*.png"));
                    file = file(~contains({file.name}, 'annotated'));
                    testCase.assertNumElements(file, 1);
                    pictures{run, k} = imread(fullfile(file.folder, file.name));
                end
            end

            testCase.verifyEqual(pictures(2, :), pictures(1, :));
        end
    end

    methods (Access = private)
        function folder = rotatingSet(testCase, name, focal)
            % Write five views of a rotating camera
            height = size(testCase.Scene, 1); width = size(testCase.Scene, 2);
            K = [focal 0 320; 0 focal 240; 0 0 1];
            toScene = [1200 0 width / 2; 0 1200 height / 2; 0 0 1];
            folder = testCase.writeViews(name, arrayfun(@(a) K * [cosd(a), 0, -sind(a); 0, 1, 0; sind(a), 0, cosd(a)] / toScene, ...
                -16:8:16, 'UniformOutput', false));
        end

        function folder = writeViews(testCase, name, views)
            % Write views of the scene to a folder
            folder = string(fullfile(testCase.Folder, name));
            mkdir(folder);

            for k = 1:numel(views)
                view = imwarp(testCase.Scene, projtform2d(views{k}), 'OutputView', imref2d([480 640]));
                imwrite(repmat(view, 1, 1, 3), fullfile(folder, sprintf('%02d.png', k)));
            end
        end
    end
end

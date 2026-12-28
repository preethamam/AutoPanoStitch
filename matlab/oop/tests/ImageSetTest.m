classdef ImageSetTest < SyntheticTestCase
    %IMAGESETTEST Tests of loading images and extracting features.

    properties (TestParameter)
        detector = {'SIFT', 'HARRIS', 'FAST', 'SURF', 'BRISK', 'ORB', 'KAZE'}
    end

    methods (TestClassSetup)
        function startWorkers(testCase)
            % A small pool starts much faster than one with all workers
            testCase.openPool();
        end
    end

    methods (Test)
        function testResizeKeepsShape(testCase)
            % One scale for both sides, and small images are not enlarged
            image = zeros(1000, 3000, 3, 'uint8');
            testCase.verifySize(autopanostitch.images.ImageSet.resizeToLimits(image, 800, 1200), [400 1200 3]);
            testCase.verifySize(autopanostitch.images.ImageSet.resizeToLimits(image, Inf, Inf), [1000 3000 3]);
        end

        function testLoad(testCase)
            % Grayscale images become RGB, and the originals are kept only if needed
            folder = testCase.applyFixture(matlab.unittest.fixtures.TemporaryFolderFixture).Folder;
            scene = im2gray(imread('hallway.jpg'));
            imwrite(scene(1:900, 1:1200), fullfile(folder, 'gray.png'));
            imwrite(repmat(scene(1:300, 1:400), 1, 1, 3), fullfile(folder, 'small.png'));
            settings = testCase.quietSettings();
            settings.Images.MaxHeight = 450;
            set = autopanostitch.images.ImageSet.load(folder, settings);
            testCase.verifyEqual(vertcat(set.Images.Size), [450 600 3; 300 400 3]);
            testCase.verifySize(set.Images(1).Pixels, [450 600 3]);
            testCase.verifyEmpty(set.Images(1).Original);
            testCase.verifyNotEmpty(set.Images(1).Keypoints);
            settings.Panorama.FullSize = true;
            set = autopanostitch.images.ImageSet.load(folder, settings);
            testCase.verifySize(set.Images(1).Original, [900 1200 3]);
        end

        function testDetectors(testCase, detector)
            % Every detector gives one descriptor per position
            settings = autopanostitch.settings.Features();
            settings.Detector = detector;
            scene = imread('cameraman.tif');
            [descriptors, keypoints] = autopanostitch.features.FeatureDetector.create(settings).extract(scene);
            testCase.verifySize(keypoints, [size(keypoints, 1), 2]);
            testCase.verifyGreaterThan(size(keypoints, 1), 10);
            if isa(descriptors, 'binaryFeatures'), descriptors = descriptors.Features; end
            testCase.verifySize(descriptors, [size(keypoints, 1), size(descriptors, 2)]);
        end
    end
end

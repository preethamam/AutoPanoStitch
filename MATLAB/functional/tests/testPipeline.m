function tests = testPipeline
    %TESTPIPELINE Tests of whole image sets, from the files to the panorama.
    tests = functiontests(localfunctions);
end

function setupOnce(testCase)
    % Settings that save to a temporary folder
    fixture = testCase.applyFixture(matlab.unittest.fixtures.TemporaryFolderFixture);
    testCase.TestData.folder = fixture.Folder;
    input = defaultInput();
    input.output.save = true;
    input.files.saveFolder = fullfile(fixture.Folder, 'results');
    testCase.TestData.input = input;
    testCase.TestData.scene = im2gray(imread('hallway.jpg'));
end

function testRotatingCamera(testCase)
    % Five views of a rotating camera become one panorama
    focal = 900; angles = -16:8:16;
    K = intrinsicMatrix(focal, 320, 240);
    scene = testCase.TestData.scene;
    toScene = [1200 0 size(scene, 2) / 2; 0 1200 size(scene, 1) / 2; 0 0 1];
    views = arrayfun(@(a) K * [cosd(a), 0, -sind(a); 0, 1, 0; sind(a), 0, cosd(a)] / toScene, angles, 'UniformOutput', false);
    panoramas = stitchViews(testCase, 'Rotating', views);
    verifyNumElements(testCase, panoramas, 1);
    verifyEqual(testCase, panoramas.images, 1:5);
    verifyFalse(testCase, panoramas.cameras(1).isPlanar);
    verifyEqual(testCase, median([panoramas.cameras.f]), focal, 'RelTol', 0.03);
end

function testFlatScan(testCase)
    % Four shifted views of a picture, stitched as a flat scan
    testCase.TestData.input.panorama.cameraMotion = 'planar';
    views = arrayfun(@(x) [1 0 -x; 0 1 -700; 0 0 1], 300 + 250 * (0:3), 'UniformOutput', false);
    panoramas = stitchViews(testCase, 'Flat', views);
    verifyNumElements(testCase, panoramas, 1);
    verifyTrue(testCase, panoramas.cameras(1).isPlanar);

    % The panorama shows the picture again
    picture = struct2cell(panoramas.pictures); picture = rgb2gray(picture{1}.panorama);
    verifyEqual(testCase, size(picture), [480, 640 + 750], 'AbsTol', 6);
    part = testCase.TestData.scene(701:1180, 301:1690);
    verifyGreaterThan(testCase, corr2(imresize(picture, size(part)), part), 0.9);
end

function panoramas = stitchViews(testCase, name, views)
    % STITCHVIEWS Write views of the scene to a folder and stitch them.
    folder = fullfile(testCase.TestData.folder, name);
    mkdir(folder);

    for k = 1:numel(views)
        view = imwarp(testCase.TestData.scene, projtform2d(views{k}), 'OutputView', imref2d([480 640]));
        imwrite(repmat(view, 1, 1, 3), fullfile(folder, sprintf('%02d.png', k)));
    end

    input = testCase.TestData.input; %#ok<NASGU> used by evalc
    [~, panoramas] = evalc('stitchImageSet(input, folder, 1)');
    verifyNotEmpty(testCase, dir(fullfile(input.files.saveFolder, ['*' name '*'])));
end

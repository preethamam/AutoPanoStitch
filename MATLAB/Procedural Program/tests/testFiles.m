function tests = testFiles
    %TESTFILES Tests of reading, resizing and saving images.
    tests = functiontests(localfunctions);
end

function testParallelJPEG(testCase)
    % The strips of writeJPEG (used above 40 megapixels) join to a valid file
    fixture = testCase.applyFixture(matlab.unittest.fixtures.TemporaryFolderFixture);
    file = fullfile(fixture.Folder, 'large.jpg');
    rng(5);
    image = imresize(uint8(255 * rand(40, 60, 3)), [7000 6000]);
    writeJPEG(image, file, 95);
    difference = abs(double(imread(file)) - double(image));
    verifyLessThan(testCase, mean(difference, 'all'), 2);
end

function testResizeKeepsShape(testCase)
    % One scale for both sides, and small images are not enlarged
    image = zeros(1000, 3000, 3, 'uint8');
    verifySize(testCase, resizeImageToLimits(image, 800, 1200), [400 1200 3]);
    verifySize(testCase, resizeImageToLimits(image, Inf, Inf), [1000 3000 3]);
end

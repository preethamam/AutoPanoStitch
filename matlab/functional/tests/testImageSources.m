function tests = testImageSources
    %TESTIMAGESOURCES Tests of HDF5 and Arrow files, 16-bit images and lists of sets.
    tests = functiontests(localfunctions);
end

function setup(testCase)
    % A folder for the files of one test
    testCase.TestData.folder = testCase.applyFixture(matlab.unittest.fixtures.TemporaryFolderFixture).Folder;
end

function testOrder(testCase)
    % Loose images come first, in the order of Windows
    folder = testCase.TestData.folder;
    writeContainer(folder, "x.png", {uint8(1)});
    for name = ["b.png", "A.jpg", "C.tif"], imwrite(zeros(4, 'uint8'), fullfile(folder, name)); end
    source = imageSource(folder);
    verifyEqual(testCase, source.names, ["A.jpg", "b.png", "C.tif"]);
    verifyEqual(testCase, source.kind, 'files');
end

function testHdf5(testCase)
    % Every image has the bytes of the original file, whatever its place
    folder = testCase.TestData.folder;
    writeContainer(folder, ["b.png", "Ä.jpg", "a.png"], {uint8([1 2 3]), uint8(4), uint8([5 6])});
    source = imageSource(folder);
    verifyEqual(testCase, source.names, ["a.png", "b.png", "Ä.jpg"]);
    verifyEqual(testCase, readContent(source, 1), uint8([5 6]));
    verifyEqual(testCase, readContent(source, 2), uint8([1 2 3]));
    verifyEqual(testCase, readContent(source, 3), uint8(4));
    [file, removeFile] = localImageFile(source, 1); %#ok<ASGLU>
    clear removeFile
    verifyFalse(testCase, isfile(file));
end

function testSeveralHdf5Files(testCase)
    % It is not clear which one is meant
    folder = testCase.TestData.folder;
    writeContainer(folder, "a.png", {uint8(1)});
    copyfile(fullfile(folder, 'images.h5'), fullfile(folder, 'other.hdf5'));
    verifyError(testCase, @() imageSource(folder), 'AutoPanoStitch:severalHdf5Files');
end

function testDamagedHdf5(testCase)
    % Wrong positions are found when the file is opened
    folder = testCase.TestData.folder;
    writeContainer(folder, "a.png", {uint8([1 2])});
    h5write(fullfile(folder, 'images.h5'), '/offsets', int64([0; 9]));
    verifyError(testCase, @() imageSource(folder), 'AutoPanoStitch:hdf5File');
end

function testArrow(testCase)
    % Both parts of a file, in the folder train, without the files of the cache
    folder = fullfile(testCase.TestData.folder, 'train');
    mkdir(folder);
    writeBytes(fullfile(folder, 'data.arrow'), arrowSample());
    writeBytes(fullfile(folder, 'cache-1.arrow'), uint8(1:9));
    source = imageSource(testCase.TestData.folder);
    verifyEqual(testCase, source.names, ["000003", "A.jpg", "c.jpg", "z.jpg"]);
    contents = arrayfun(@(k) string(char(readContent(source, k))), 1:3);
    verifyEqual(testCase, contents, ["second", "first", "third"]);
    verifyError(testCase, @() localImageFile(source, 4), 'AutoPanoStitch:noImageData');
end

function testDamagedArrow(testCase)
    % A damaged file gives an error or fewer images, but nothing else
    sample = arrowSample();
    file = fullfile(testCase.TestData.folder, 'data.arrow');
    writeBytes(file, sample(1:600));
    verifyError(testCase, @() arrowImages(file), 'AutoPanoStitch:arrowFile');

    for at = [1, 5, 9:16:520]
        damaged = sample;
        damaged(at) = bitxor(damaged(at), 255);
        writeBytes(file, damaged);

        try
            names = arrowImages(file);
            verifyLessThanOrEqual(testCase, numel(names), 4);
        catch ME
            verifyEqual(testCase, ME.identifier, 'AutoPanoStitch:arrowFile');
        end

    end

end

function testToneRange(testCase)
    % 0.1 % of the pixels at both ends are left out, and the result is rounded
    counts = zeros(65536, 1);
    counts([1, 101, 201, 65536]) = [1, 5000, 5000, 1];
    verifyEqual(testCase, toneRange(counts), [100 200]);
    verifyEqual(testCase, reduceTones(uint16([0 100 101; 150 200 65535]), [100 200]), uint8([0 0 3; 128 255 255]));
    counts(:) = 0; counts(65536) = 7;
    verifyEqual(testCase, toneRange(counts), [65534 65535]);
end

function testLoad(testCase)
    % 16-bit images get one range, 8-bit ones stay, and containers give the same
    folder = testCase.TestData.folder;
    loose = fullfile(folder, 'loose'); packed = fullfile(folder, 'packed');
    mkdir(loose); mkdir(packed);
    scene = im2gray(imread('hallway.jpg'));
    scene = scene(1:300, 1:400);
    imwrite(1000 + 4 * uint16(scene), fullfile(loose, '1.png'));
    imwrite(scene, fullfile(loose, '2.png'));
    imwrite(1000 + 2 * uint16(scene), fullfile(loose, '3.tif'));
    names = ["1.png", "2.png", "3.tif"];
    contents = arrayfun(@(name) readBytes(fullfile(loose, name)), names, 'UniformOutput', false);
    writeContainer(packed, names, contents);
    input = defaultInput();
    images = loadImages(input, loose);
    verifyEqual(testCase, loadImages(input, packed), images);
    verifyClass(testCase, images(1).image, 'uint8');
    verifyEqual(testCase, images(2).image, repmat(scene, 1, 1, 3));
    first = 1000 + 4 * uint16(scene); third = 1000 + 2 * uint16(scene);
    range = toneRange(accumarray(double([first(:); third(:)]) + 1, 1, [65536, 1]));
    verifyEqual(testCase, images(1).image, repmat(reduceTones(first, range), 1, 1, 3));
    verifyEqual(testCase, images(3).image, repmat(reduceTones(third, range), 1, 1, 3));
end

function testSetList(testCase)
    % Comments and empty lines are left out, and the order is kept
    folder = testCase.TestData.folder;
    for name = ["a", "b c", "d"], mkdir(fullfile(folder, name)); end
    list = fullfile(folder, 'list.txt');
    writeBytes(list, [uint8([239 187 191]), uint8(sprintf('d/\r\n# text\r\n\r\n  b c \r\n%s\n', fullfile(folder, 'a')))]);
    files = struct('imageFolder', folder, 'subfolder', '', 'setList', list);
    [~, names] = fileparts(imageSetFolders(files));
    verifyEqual(testCase, names, ["d", "b c", "a"]);
    writeBytes(list, uint8(sprintf('d\nmissing\n')));
    verifyError(testCase, @() imageSetFolders(files), 'AutoPanoStitch:setList');
    files.setList = '';
    [~, names] = fileparts(imageSetFolders(files));
    verifyEqual(testCase, names, ["a", "b c", "d"]);
end

function writeContainer(folder, names, contents)
    % WRITECONTAINER Write images.h5 with the given files.
    file = fullfile(folder, 'images.h5');
    data = [contents{:}];
    h5create(file, '/data', numel(data), 'Datatype', 'uint8');
    h5write(file, '/data', data(:));
    h5create(file, '/offsets', numel(names) + 1, 'Datatype', 'int64');
    h5write(file, '/offsets', int64([0; cumsum(cellfun(@numel, contents(:)))]));
    h5create(file, '/names', numel(names), 'Datatype', 'string');
    h5write(file, '/names', names(:));
end

function content = readContent(source, index)
    % READCONTENT Bytes of an image of a set.
    [file, removeFile] = localImageFile(source, index); %#ok<ASGLU>
    content = readBytes(file);
end

function bytes = readBytes(file)
    % READBYTES Content of a file.
    id = fopen(file, 'r');
    bytes = fread(id, [1, Inf], '*uint8');
    fclose(id);
end

function writeBytes(file, bytes)
    % WRITEBYTES Write a file.
    id = fopen(file, 'w');
    fwrite(id, bytes);
    fclose(id);
end

function bytes = arrowSample()
    % ARROWSAMPLE File of the library pyarrow with the columns label, tags, class, image, after.
    % Two parts with two rows each: "third" (photos/c.jpg), "first" (A.jpg), "second" (no
    % name) and no image (z.jpg).
    bytes = matlab.net.base64decode([ ...
        '//////gBAAAQAAAAAAAKAA4ABgAFAAgACgAAAAABBAAQAAAAAAAKAAwAAAAEAAgACgAAAAwAAAAEAAAAAAAAAAUAAACEAQAA', ...
        'GAEAAMwAAAA4AAAABAAAAKD+//8AAAEDEAAAABwAAAAEAAAAAAAAAAUAAABhZnRlcgAGAAgABgAGAAAAAAACAND+//8AAAEN', ...
        'GAAAACAAAAAEAAAAAgAAAEAAAAAUAAAABQAAAGltYWdlAAAABP///wD///8AAAEFEAAAABgAAAAEAAAAAAAAAAQAAABwYXRo', ...
        'AAAAACz///8o////AAABBBAAAAAYAAAABAAAAAAAAAAFAAAAYnl0ZXMAAABU////EAAYAAgABgAHAAwAEAAUABAAAAAAAAEF', ...
        'FAAAADgAAAAgAAAABAAAAAAAAAAFAAAAY2xhc3MAAAAIAAgAAAAEAAgAAAAEAAAAZP///wAAAAEgAAAArP///6j///8AAAEM', ...
        'FAAAABwAAAAEAAAAAQAAABQAAAAEAAAAdGFncwAAAADY////1P///wAAAQUQAAAAHAAAAAQAAAAAAAAABAAAAGl0ZW0AAAAA', ...
        'BAAEAAQAAAAQABQACAAGAAcADAAAABAAEAAAAAAAAQIQAAAAIAAAAAQAAAAAAAAABQAAAGxhYmVsAAAACAAMAAgABwAIAAAA', ...
        'AAAAAUAAAAD/////qAAAABQAAAAAAAAADAAUAAYABQAIAAwADAAAAAACBAAUAAAAEAAAAAAAAAAIAAoAAAAEAAgAAAAQAAAA', ...
        'AAAKABgADAAEAAgACgAAAEwAAAAQAAAAAQAAAAAAAAAAAAAAAwAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAgAAAAAAAAA', ...
        'CAAAAAAAAAABAAAAAAAAAAAAAAABAAAAAQAAAAAAAAAAAAAAAAAAAAAAAAABAAAAeAAAAAAAAAD/////+AEAABQAAAAAAAAA', ...
        'DAAWAAYABQAIAAwADAAAAAADBAAYAAAAyAAAAAAAAAAAAAoAGAAMAAQACAAKAAAAPAEAABAAAAACAAAAAAAAAAAAAAASAAAA', ...
        'AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAIAAAAAAAAAAgAAAAAAAAAAAAAAAAAAAAIAAAAAAAAAAMAAAAAAAAADAAAAAAAAAA', ...
        'AAAAAAAAAAAwAAAAAAAAABQAAAAAAAAASAAAAAAAAAAIAAAAAAAAAFAAAAAAAAAAAAAAAAAAAABQAAAAAAAAABAAAAAAAAAA', ...
        'YAAAAAAAAAAAAAAAAAAAAGAAAAAAAAAAAAAAAAAAAABgAAAAAAAAAAwAAAAAAAAAcAAAAAAAAAAQAAAAAAAAAIAAAAAAAAAA', ...
        'AAAAAAAAAACAAAAAAAAAAAwAAAAAAAAAkAAAAAAAAAAWAAAAAAAAAKgAAAAAAAAAAAAAAAAAAACoAAAAAAAAACAAAAAAAAAA', ...
        'AAAAAAgAAAACAAAAAAAAAAAAAAAAAAAAAgAAAAAAAAAAAAAAAAAAAAQAAAAAAAAAAAAAAAAAAAACAAAAAAAAAAAAAAAAAAAA', ...
        'AgAAAAAAAAAAAAAAAAAAAAIAAAAAAAAAAAAAAAAAAAACAAAAAAAAAAAAAAAAAAAAAgAAAAAAAAAAAAAAAAAAAAEAAAAAAAAA', ...
        'AgAAAAAAAAADAAAAAAAAAAQAAAAAAAAAAAAAAAIAAAAEAAAAAAAAAAAAAAABAAAAAgAAAAMAAAAEAAAAAAAAAGFiYWJhYmFi', ...
        'AAAAAAAAAAAAAAAAAAAAAAAAAAAFAAAACgAAAAAAAAB0aGlyZGZpcnN0c2Vjb25kAAAAAAwAAAARAAAAAAAAAHBob3Rvcy9j', ...
        'LmpwZ0EuanBnei5qcGcAAAAAAAAAAPg/AAAAAAAA+D8AAAAAAAD4PwAAAAAAAPg///////gBAAAUAAAAAAAAAAwAFgAGAAUA', ...
        'CAAMAAwAAAAAAwQAGAAAAJgAAAAAAAAAAAAKABgADAAEAAgACgAAADwBAAAQAAAAAgAAAAAAAAAAAAAAEgAAAAAAAAAAAAAA', ...
        'AAAAAAAAAAAAAAAAAAAAABAAAAAAAAAAEAAAAAAAAAAAAAAAAAAAABAAAAAAAAAADAAAAAAAAAAgAAAAAAAAAAAAAAAAAAAA', ...
        'IAAAAAAAAAAUAAAAAAAAADgAAAAAAAAABAAAAAAAAABAAAAAAAAAAAAAAAAAAAAAQAAAAAAAAAAIAAAAAAAAAEgAAAAAAAAA', ...
        'AAAAAAAAAABIAAAAAAAAAAEAAAAAAAAAUAAAAAAAAAAMAAAAAAAAAGAAAAAAAAAABgAAAAAAAABoAAAAAAAAAAEAAAAAAAAA', ...
        'cAAAAAAAAAAMAAAAAAAAAIAAAAAAAAAABQAAAAAAAACIAAAAAAAAAAAAAAAAAAAAiAAAAAAAAAAQAAAAAAAAAAAAAAAIAAAA', ...
        'AgAAAAAAAAAAAAAAAAAAAAIAAAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAAAAAgAAAAAAAAAAAAAAAAAAAAIAAAAAAAAA', ...
        'AAAAAAAAAAACAAAAAAAAAAEAAAAAAAAAAgAAAAAAAAABAAAAAAAAAAIAAAAAAAAAAAAAAAAAAAADAAAAAAAAAAQAAAAAAAAA', ...
        'AAAAAAIAAAAEAAAAAAAAAAAAAAABAAAAAgAAAAMAAAAEAAAAAAAAAGFiYWIAAAAAAAAAAAAAAAABAAAAAAAAAAAAAAAGAAAA', ...
        'BgAAAAAAAABzZWNvbmQAAAIAAAAAAAAAAAAAAAAAAAAFAAAAAAAAAHouanBnAAAAAAAAAAAA+D8AAAAAAAD4P/////8AAAAA']);
end

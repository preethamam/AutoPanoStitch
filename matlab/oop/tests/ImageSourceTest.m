classdef ImageSourceTest < SyntheticTestCase
    %IMAGESOURCETEST Tests of HDF5 and Arrow files, 16-bit images and lists of sets.

    properties
        % Temporary folder of one test
        Folder
    end

    methods (TestClassSetup)
        function startWorkers(testCase)
            % A small pool starts much faster than one with all workers
            testCase.openPool();
        end
    end

    methods (TestMethodSetup)
        function makeFolder(testCase)
            % A folder for the files of the test
            testCase.Folder = testCase.applyFixture(matlab.unittest.fixtures.TemporaryFolderFixture).Folder;
        end
    end

    methods (Test)
        function testOrder(testCase)
            % Loose images come first, in the order of Windows
            testCase.writeContainer(testCase.Folder, "x.png", {uint8(1)});
            for name = ["b.png", "A.jpg", "C.tif"], imwrite(zeros(4, 'uint8'), fullfile(testCase.Folder, name)); end
            source = autopanostitch.images.ImageSource.open(testCase.Folder);
            testCase.verifyEqual(source.Names, ["A.jpg", "b.png", "C.tif"]);
            testCase.verifyClass(source, 'autopanostitch.images.FolderSource');
        end

        function testHdf5(testCase)
            % Every image has the bytes of the original file, whatever its place
            testCase.writeContainer(testCase.Folder, ["b.png", "Ä.jpg", "a.png"], {uint8([1 2 3]), uint8(4), uint8([5 6])});
            source = autopanostitch.images.ImageSource.open(testCase.Folder);
            testCase.verifyEqual(source.Names, ["a.png", "b.png", "Ä.jpg"]);
            testCase.verifyEqual(testCase.content(source, 1), uint8([5 6]));
            testCase.verifyEqual(testCase.content(source, 2), uint8([1 2 3]));
            testCase.verifyEqual(testCase.content(source, 3), uint8(4));
            [file, removeFile] = source.localFile(1); %#ok<ASGLU>
            clear removeFile
            testCase.verifyFalse(isfile(file));
        end

        function testProblems(testCase)
            % Wrong positions and several files are errors; the count is 0 then
            file = fullfile(testCase.Folder, 'images.h5');
            testCase.verifyEqual(autopanostitch.images.ImageSource.count(testCase.Folder), 0);
            testCase.writeContainer(testCase.Folder, "a.png", {uint8([1 2])});
            testCase.verifyEqual(autopanostitch.images.ImageSource.count(testCase.Folder), 1);
            h5write(file, '/offsets', int64([0; 9]));
            testCase.verifyError(@() autopanostitch.images.ImageSource.open(testCase.Folder), 'autopanostitch:Hdf5Source:File');
            testCase.verifyEqual(autopanostitch.images.ImageSource.count(testCase.Folder), 0);
            copyfile(file, fullfile(testCase.Folder, 'other.hdf5'));
            testCase.verifyError(@() autopanostitch.images.ImageSource.open(testCase.Folder), 'autopanostitch:ImageSource:Several');
        end

        function testArrow(testCase)
            % Both parts of a file, in the folder train, without the files of the cache
            train = fullfile(testCase.Folder, 'train');
            mkdir(train);
            testCase.writeBytes(fullfile(train, 'data.arrow'), testCase.arrowSample());
            testCase.writeBytes(fullfile(train, 'cache-1.arrow'), uint8(1:9));
            source = autopanostitch.images.ImageSource.open(testCase.Folder);
            testCase.verifyEqual(source.Names, ["000003", "A.jpg", "c.jpg", "z.jpg"]);
            contents = arrayfun(@(k) string(char(testCase.content(source, k))), 1:3);
            testCase.verifyEqual(contents, ["second", "first", "third"]);
            testCase.verifyError(@() source.localFile(4), 'autopanostitch:ArrowFile:NoData');
        end

        function testDamagedArrow(testCase)
            % A damaged file gives an error or fewer images, but nothing else
            sample = testCase.arrowSample();
            file = fullfile(testCase.Folder, 'data.arrow');
            testCase.writeBytes(file, sample(1:600));
            testCase.verifyError(@() autopanostitch.images.ArrowFile(file), 'autopanostitch:ArrowFile:Damaged');

            for at = [1, 5, 9:16:520]
                damaged = sample;
                damaged(at) = bitxor(damaged(at), 255);
                testCase.writeBytes(file, damaged);

                try
                    testCase.verifyLessThanOrEqual(numel(autopanostitch.images.ArrowFile(file).Names), 4);
                catch ME
                    testCase.verifyEqual(ME.identifier, 'autopanostitch:ArrowFile:Damaged');
                end
            end
        end

        function testToneRange(testCase)
            % 0.1 % of the pixels at both ends are left out, and the result is rounded
            counts = zeros(65536, 1);
            counts([1, 101, 201, 65536]) = [1, 5000, 5000, 1];
            range = autopanostitch.images.ToneRange.ofCounts(counts);
            testCase.verifyEqual([range.Low, range.High], [100 200]);
            testCase.verifyEqual(range.reduce(uint16([0 100 101; 150 200 65535])), uint8([0 0 3; 128 255 255]));
            counts(:) = 0; counts(65536) = 7;
            range = autopanostitch.images.ToneRange.ofCounts(counts);
            testCase.verifyEqual([range.Low, range.High], [65534 65535]);
        end

        function testLoad(testCase)
            % 16-bit images get one range, 8-bit ones stay, and containers give the same
            loose = fullfile(testCase.Folder, 'loose'); packed = fullfile(testCase.Folder, 'packed');
            mkdir(loose); mkdir(packed);
            scene = im2gray(imread('hallway.jpg'));
            scene = scene(1:300, 1:400);
            imwrite(1000 + 4 * uint16(scene), fullfile(loose, '1.png'));
            imwrite(scene, fullfile(loose, '2.png'));
            imwrite(1000 + 2 * uint16(scene), fullfile(loose, '3.tif'));
            names = ["1.png", "2.png", "3.tif"];
            contents = arrayfun(@(name) testCase.readBytes(fullfile(loose, name)), names, 'UniformOutput', false);
            testCase.writeContainer(packed, names, contents);
            images = autopanostitch.images.ImageSet.load(loose, testCase.quietSettings()).Images;
            testCase.verifyEqual(autopanostitch.images.ImageSet.load(packed, testCase.quietSettings()).Images, images);
            testCase.verifyClass(images(1).Pixels, 'uint8');
            testCase.verifyEqual(images(2).Pixels, repmat(scene, 1, 1, 3));
            first = 1000 + 4 * uint16(scene); third = 1000 + 2 * uint16(scene);
            range = autopanostitch.images.ToneRange.ofCounts(autopanostitch.images.ToneRange.count([first; third]));
            testCase.verifyEqual(images(1).Pixels, repmat(range.reduce(first), 1, 1, 3));
            testCase.verifyEqual(images(3).Pixels, repmat(range.reduce(third), 1, 1, 3));
        end

        function testSetList(testCase)
            % Comments and empty lines are left out, and the order is kept
            for name = ["a", "b c", "d"], mkdir(fullfile(testCase.Folder, name)); end
            list = fullfile(testCase.Folder, 'list.txt');
            text = sprintf('d/\r\n# text\r\n\r\n  b c \r\n%s\n', fullfile(testCase.Folder, 'a'));
            testCase.writeBytes(list, [uint8([239 187 191]), uint8(text)]);
            [~, names] = fileparts(autopanostitch.Stitcher.imageFolders(testCase.Folder, list));
            testCase.verifyEqual(names, ["d", "b c", "a"]);
            testCase.writeBytes(list, uint8(sprintf('d\nmissing\n')));
            testCase.verifyError(@() autopanostitch.Stitcher.imageFolders(testCase.Folder, list), 'autopanostitch:Stitcher:SetList');
            [~, names] = fileparts(autopanostitch.Stitcher.imageFolders(testCase.Folder));
            testCase.verifyEqual(names, ["a", "b c", "d"]);
        end
    end

    methods (Static)
        function writeContainer(folder, names, contents)
            % Write images.h5 with the given files
            file = fullfile(folder, 'images.h5');
            data = [contents{:}];
            h5create(file, '/data', numel(data), 'Datatype', 'uint8');
            h5write(file, '/data', data(:));
            h5create(file, '/offsets', numel(names) + 1, 'Datatype', 'int64');
            h5write(file, '/offsets', int64([0; cumsum(cellfun(@numel, contents(:)))]));
            h5create(file, '/names', numel(names), 'Datatype', 'string');
            h5write(file, '/names', names(:));
        end

        function bytes = content(source, index)
            % Bytes of an image of a set
            [file, removeFile] = source.localFile(index); %#ok<ASGLU>
            bytes = ImageSourceTest.readBytes(file);
        end

        function bytes = readBytes(file)
            % Content of a file
            id = fopen(file, 'r');
            bytes = fread(id, [1, Inf], '*uint8');
            fclose(id);
        end

        function writeBytes(file, bytes)
            % Write a file
            id = fopen(file, 'w');
            fwrite(id, bytes);
            fclose(id);
        end

        function bytes = arrowSample()
            % File of the library pyarrow with the columns label, tags, class, image and after.
            % Two parts with two rows each: "third" (photos/c.jpg), "first" (A.jpg), "second"
            % (no name) and no image (z.jpg)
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
    end
end

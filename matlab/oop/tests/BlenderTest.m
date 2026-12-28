classdef BlenderTest < RenderingTestCase
    %BLENDERTEST Tests of the gains, seams and blending.

    properties (TestParameter)
        % Blending method and seam finder
        mode = struct('seams', {{'multiband', 'graphcut'}}, 'multiband', {{'multiband', 'none'}}, ...
            'linear', {{'linear', 'none'}}, 'none', {{'none', 'none'}})
    end

    methods (Test)
        function testTileSizeKeepsPixels(testCase, mode)
            % Tiles and the number of GPUs must not change the panorama
            [testCase.Options.Blending.Method, testCase.Options.Blending.SeamFinder] = mode{:};
            testCase.Options.Resolution = 500;
            testCase.Options.TileSize = 4096;
            whole = testCase.render('cylindrical').panorama;
            testCase.Options.TileSize = 200;
            testCase.verifyEqual(testCase.render('cylindrical').panorama, whole);
            testCase.Options.MaxGPUs = 1;
            testCase.verifyEqual(testCase.render('cylindrical').panorama, whole);
        end

        function testCpuEqualsGpu(testCase, mode)
            % Without a GPU, the panorama is nearly the same
            testCase.assumeGreaterThan(gpuDeviceCount, 0);
            testCase.assumeNotEqual(mode{2}, 'graphcut'); % a seam can move by a pixel
            [testCase.Options.Blending.Method, testCase.Options.Blending.SeamFinder] = mode{:};
            onGpu = testCase.render('spherical').panorama;
            testCase.Options.UseGPU = false;
            onCpu = testCase.render('spherical').panorama;
            testCase.verifyLessThan(mean(abs(double(onCpu) - double(onGpu)), 'all'), 0.05);
        end

        function testThreads(testCase)
            % One thread gives the panorama of all threads
            testCase.Options.UseGPU = false;
            all = testCase.render('cylindrical').panorama;
            previous = maxNumCompThreads(1);
            restore = onCleanup(@() maxNumCompThreads(previous));
            one = testCase.render('cylindrical').panorama;
            testCase.verifyLessThanOrEqual(max(abs(double(one) - double(all)), [], 'all'), 1);
            clear restore
        end

        function testGains(testCase)
            % Images of the same scene with different brightness become equally bright
            scene = imresize(uint8(100 + 60 * rand(20, 27, 3)), [300 400]);
            testCase.Cameras = repmat(testCase.Cameras(3), 1, 2);
            testCase.Pictures = {scene, uint8(0.8 * double(scene))};
            rig = autopanostitch.rendering.CameraRig(testCase.Cameras, repmat([300 400 3], 2, 1));
            projection = autopanostitch.projections.Projection.create("planar");
            canvas = projection.createCanvas(rig, 1, testCase.Options);
            coverage = autopanostitch.blending.Coverage(canvas, false);
            gains = autopanostitch.blending.GainCompensator(autopanostitch.settings.Gains()).compute( ...
                testCase.Pictures, canvas, coverage, false);
            testCase.verifyEqual(double(gains(2, :) ./ gains(1, :)), 1.25 * [1 1 1], 'RelTol', 0.06);
        end

        function testSizeLimits(testCase)
            % The panorama is reduced to the largest width with the same aspect ratio
            whole = size(testCase.render('cylindrical').panorama);
            testCase.Options.Panorama.MaxWidth = 200;
            small = size(testCase.render('cylindrical').panorama);
            testCase.verifyLessThanOrEqual(small(2), 200);
            testCase.verifyEqual(small(2) / small(1), whole(2) / whole(1), 'RelTol', 0.03);
        end
    end
end

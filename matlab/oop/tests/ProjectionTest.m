classdef ProjectionTest < RenderingTestCase
    %PROJECTIONTEST Tests of the projections and the canvas.

    properties (TestParameter)
        name = {'planar', 'cylindrical', 'spherical', 'equirectangular', 'stereographic', 'mercator', ...
            'vedutismo', 'fisheye', 'orthographic', 'transverseCylindrical', 'transverseSpherical', ...
            'transverseMercator', 'transverseVedutismo', 'circularFisheye', 'stereographicDown', ...
            'littlePlanet', 'cubeFace', 'fullSphere'}
        % Angles of the cameras, tilt, and the projection for them
        view = struct('narrow', {{-10:10:10, 0, "Planar"}}, 'wide', {{-60:15:60, 0, "Cylindrical"}}, ...
            'tall', {{-60:15:60, 40, "Spherical"}})
    end

    methods (Test)
        function testNames(testCase)
            % The parameters above cover every projection
            testCase.verifyEqual(sort(string(testCase.nameList())), sort(autopanostitch.projections.Projection.names()));
        end

        function testRender(testCase, name)
            % Every projection gives a filled panorama of a sensible size
            testCase.Options.Resolution = 200;
            panorama = testCase.render(name).panorama;
            testCase.verifyClass(panorama, 'uint8');
            testCase.verifyGreaterThan(min(size(panorama, 1:2)), 50);
            testCase.verifyGreaterThan(mean(any(panorama > 0, 3), 'all'), 0.4);
        end

        function testForwardAndInverse(testCase, name)
            % A pixel of the canvas shows the image point that is projected to it
            testCase.Options.Resolution = 200;
            canvas = testCase.render(name).canvas;
            [x, y] = meshgrid(1:400, 1:300);
            ramp = single(cat(3, x / 400, y / 300, 0 * x));
            rgb = gather(canvas.warp(ramp, 5, 1:canvas.Size(2), 1:canvas.Size(1), UseGPU = false));

            for point = [100 200 300; 80 150 220]
                [col, row] = canvas.position(canvas.ToImage(:, :, 5) \ [point; 1]);
                testCase.verifyEqual(squeeze(rgb(round(row), round(col), 1:2))' .* [400 300], ...
                    single(point'), 'AbsTol', single(4));
            end
        end

        function testAutomaticChoice(testCase, view)
            % The projection follows from the angles that the images cover
            cameras = testCase.rotatingScene(view{1}, 500, [300 400]);
            tilt = [1 0 0; 0 cosd(view{2}) -sind(view{2}); 0 sind(view{2}) cosd(view{2})];
            for k = 1:numel(cameras), cameras(k).R = tilt * cameras(k).R; end
            rig = autopanostitch.rendering.CameraRig(cameras, repmat([300 400 3], numel(cameras), 1));
            projection = autopanostitch.projections.Projection.choose(rig);
            testCase.verifyClass(projection, "autopanostitch.projections." + view{3});
        end
    end

    methods (Static)
        function names = nameList()
            % Projections of the test parameter
            names = ?ProjectionTest;
            names = findobj(names.PropertyList, 'Name', 'name').DefaultValue;
        end
    end
end

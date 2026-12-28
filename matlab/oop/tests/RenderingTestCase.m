classdef (Abstract) RenderingTestCase < SyntheticTestCase
    %RENDERINGTESTCASE Base class of the tests that render five overlapping images.

    properties
        Cameras
        Pictures
        Options
    end

    methods (TestMethodSetup)
        function createScene(testCase)
            % Images of a rotating camera
            rng(4);
            testCase.Cameras = testCase.rotatingScene(-30:15:30, 500, [300 400]);
            testCase.Pictures = testCase.smoothPictures(5, [300 400]);
            testCase.Options = autopanostitch.rendering.RenderOptions();
            testCase.Options.Resolution = 300;
        end
    end

    methods
        function result = render(testCase, name)
            % Render the scene with the options of the test case
            result = autopanostitch.rendering.PanoramaRenderer(testCase.Options).render( ...
                testCase.Pictures, testCase.Cameras, name, 3);
        end
    end
end

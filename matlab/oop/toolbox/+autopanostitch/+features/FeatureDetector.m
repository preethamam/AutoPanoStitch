classdef (Abstract) FeatureDetector
    %FEATUREDETECTOR Finds keypoints and their descriptors in an image.
    %
    % Syntax
    %   detector = autopanostitch.features.FeatureDetector.create(settings)
    %   [descriptors, keypoints] = detector.extract(image)
    %
    % See also: autopanostitch.images.ImageSet, autopanostitch.settings.Features

    methods
        function [descriptors, keypoints] = extract(obj, image)
            %EXTRACT Find the features of an image.
            %
            % Syntax
            %   [descriptors, keypoints] = obj.extract(image)
            %
            % Inputs
            %   image - RGB or grayscale image.
            %
            % Outputs
            %   descriptors - K-by-D matrix or binaryFeatures object.
            %   keypoints   - K-by-2 positions [x y].

            arguments
                obj (1, 1) autopanostitch.features.FeatureDetector
                image {mustBeNumeric}
            end

            if size(image, 3) > 1, image = rgb2gray(image); end
            [descriptors, keypoints] = obj.extractGray(image);
        end
    end

    methods (Access = protected)
        function [descriptors, keypoints] = extractGray(obj, gray)
            %EXTRACTGRAY Find the features of a grayscale image.
            %
            % Syntax
            %   [descriptors, keypoints] = obj.extractGray(gray)
            %
            % Inputs
            %   gray - Grayscale image.
            %
            % Outputs
            %   descriptors, keypoints - See extract.

            arguments
                obj (1, 1)
                gray (:, :) {mustBeNumeric}
            end

            [descriptors, points] = extractFeatures(gray, obj.detect(gray));
            keypoints = double(points.Location);
        end

        function points = detect(obj, gray) %#ok<STOUT>
            %DETECT Find the interest points; each detector has its own version.
            %
            % Syntax
            %   points = obj.detect(gray)
            %
            % Inputs
            %   gray - Grayscale image.
            %
            % Outputs
            %   points - Points object of the Computer Vision Toolbox.

            arguments
                obj (1, 1)
                gray (:, :) {mustBeNumeric} %#ok<INUSA>
            end

            error('autopanostitch:FeatureDetector:Missing', 'The class %s has no method detect.', class(obj));
        end
    end

    methods (Static)
        function detector = create(settings)
            %CREATE Detector chosen by the setting Features.Detector.
            %
            % Syntax
            %   detector = FeatureDetector.create(settings)
            %
            % Inputs
            %   settings - Settings group Features.
            %
            % Outputs
            %   detector - Object of a subclass.

            arguments
                settings (1, 1) autopanostitch.settings.Features
            end

            switch settings.Detector
                case "SIFT", detector = autopanostitch.features.SiftDetector(settings);
                case "vl_SIFT", detector = autopanostitch.features.VlSiftDetector();
                case "HARRIS", detector = autopanostitch.features.HarrisDetector();
                case "FAST", detector = autopanostitch.features.FastDetector();
                case "SURF", detector = autopanostitch.features.SurfDetector();
                case "BRISK", detector = autopanostitch.features.BriskDetector();
                case "ORB", detector = autopanostitch.features.OrbDetector();
                case "KAZE", detector = autopanostitch.features.KazeDetector();
            end
        end
    end
end

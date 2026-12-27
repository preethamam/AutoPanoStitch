classdef PanoramaWriter
    %PANORAMAWRITER Annotates, crops and saves panoramas.
    %
    % Syntax
    %   writer = autopanostitch.PanoramaWriter(settings, log)
    %   annotated = writer.annotate(result)
    %   [files, cropped] = writer.save(panorama, annotated, projection, fileEnd)
    %
    % Inputs
    %   settings - Settings object; uses Output, Files.SaveFolder and
    %              Panorama.CanvasColor.
    %   log      - MessageLog object (default: a silent one).
    %
    % See also: autopanostitch.Stitcher, autopanostitch.settings.Output

    properties (SetAccess = immutable)
        Output (1, 1) autopanostitch.settings.Output
        Folder (1, 1) string
        CanvasColor (1, 1) string
        Log
    end

    methods
        function obj = PanoramaWriter(settings, log)
            arguments
                settings (1, 1) autopanostitch.Settings = autopanostitch.Settings()
                log (1, 1) autopanostitch.internal.MessageLog = autopanostitch.internal.MessageLog()
            end

            obj.Output = settings.Output;
            obj.Folder = settings.Files.SaveFolder;
            obj.CanvasColor = settings.Panorama.CanvasColor;
            obj.Log = log;

            if obj.Output.Save && obj.Folder == ""
                error('autopanostitch:PanoramaWriter:Folder', ...
                    'Set the setting Files.SaveFolder, or Output.Save = false.');
            end
        end

        function annotated = annotate(obj, result)
            %ANNOTATE Copy of a panorama with the outlines and numbers of the images.
            %
            % Syntax
            %   annotated = obj.annotate(result)
            %
            % Inputs
            %   result - Struct from PanoramaRenderer.render.
            %
            % Outputs
            %   annotated - uint8 image, [] if neither is wanted.

            arguments
                obj (1, 1)
                result (1, 1) struct
            end

            annotated = [];
            if ~obj.Output.ImageOutlines && ~obj.Output.ImageNumbers, return, end
            annotated = autopanostitch.internal.PanoramaAnnotator().annotate(result.panorama, result.canvas, ...
                result.coverage, result.crop, obj.Output.ImageOutlines, obj.Output.ImageNumbers, result.useGPU);
        end

        function [files, cropped] = save(obj, panorama, annotated, projection, fileEnd)
            %SAVE Crop a panorama and write the files.
            %
            % Syntax
            %   [files, cropped] = obj.save(panorama, annotated, projection, fileEnd)
            %
            % Inputs
            %   panorama   - RGB image.
            %   annotated  - Annotated copy or [].
            %   projection - Projection name, the start of the file names.
            %   fileEnd    - Rest of the file names, without extension.
            %
            % Outputs
            %   files   - 1-by-F string array of the written files.
            %   cropped - Cropped copy, [] if Output.Crop is false.

            arguments
                obj (1, 1)
                panorama (:, :, 3) {mustBeNumeric}
                annotated (:, :, :) {mustBeNumeric}
                projection (1, 1) string
                fileEnd (1, 1) string
            end

            files = strings(1, 0);
            cropped = [];
            timer = tic;

            if obj.Output.Crop
                cropped = obj.crop(panorama);
                obj.Log.add('Cropped %s panorama in : %f seconds\n', projection, toc(timer));
            end

            if ~obj.Output.Save, return, end
            if ~isfolder(obj.Folder), mkdir(obj.Folder); end
            pictures = {panorama, cropped, annotated};
            kinds = ["", "_cropped", "_annotated"];

            for k = find(~cellfun(@isempty, pictures))
                files(end + 1) = obj.write(pictures{k}, fullfile(obj.Folder, projection + kinds(k) + fileEnd)); %#ok<AGROW>
            end

            obj.Log.add('Crop and save time: %f seconds\n', toc(timer));
        end

        function [cropped, box] = crop(obj, panorama)
            %CROP Cut out the largest rectangle without canvas pixels.
            %
            % Syntax
            %   [cropped, box] = obj.crop(panorama)
            %
            % Inputs
            %   panorama - RGB image.
            %
            % Outputs
            %   cropped - Part of the panorama; all of it if it has only background.
            %   box     - [firstRow lastRow firstCol lastCol] of this part.

            arguments
                obj (1, 1)
                panorama (:, :, 3) {mustBeNumeric, mustBeNonempty}
            end

            % true inside the images, false in the background
            gray = rgb2gray(panorama);

            if obj.CanvasColor == "black"
                inside = imbinarize(gray, obj.Output.BlackRange / 255);
            else
                inside = ~imbinarize(gray, obj.Output.WhiteRange / 255);
            end

            % Dark or bright spots inside the images are not background
            box = obj.largestRectangle(imfill(inside, 'holes'));

            if isempty(box)
                warning('autopanostitch:PanoramaWriter:Background', 'Cannot crop the image. It has only background.');
                box = [1, size(panorama, 1), 1, size(panorama, 2)];
            end

            cropped = panorama(box(1):box(2), box(3):box(4), :);
        end
    end

    methods (Access = private)
        function file = write(obj, picture, name)
            %WRITE Write one picture in the format of the setting Output.Format.
            %
            % Syntax
            %   file = obj.write(picture, name)
            %
            % Inputs
            %   picture - Image.
            %   name    - File name without extension.
            %
            % Outputs
            %   file - File name with extension.

            arguments
                obj (1, 1)
                picture (:, :, :) {mustBeNumeric}
                name (1, 1) string
            end

            format = obj.Output.Format;

            if format == "jpg" && max(size(picture, 1:2)) > 65500
                warning('autopanostitch:PanoramaWriter:TooLargeForJPEG', ...
                    'JPEG files are limited to 65500 pixels per side; saving %s as PNG.', name);
                format = "png";
            end

            file = name + "." + format;

            switch format
                case "jpg", autopanostitch.internal.JpegWriter.write(picture, char(file), obj.Output.JpegQuality);
                case "png", imwrite(picture, file);
                case "tif", imwrite(picture, file, 'Compression', 'lzw');
            end
        end
    end

    methods (Static)
        function copyFiles(files, source, projection)
            %COPYFILES Save the files of a picture under a second projection name.
            %
            % Syntax
            %   obj.copyFiles(files, source, projection)
            %
            % Inputs
            %   files      - Files of the picture (string array, may be empty).
            %   source     - Projection name at the start of their names.
            %   projection - Projection name of the copies.

            arguments
                files (1, :) string
                source (1, 1) string
                projection (1, 1) string
            end

            for file = files
                [folder, name, extension] = fileparts(file);
                copyfile(file, fullfile(folder, projection + extractAfter(name, strlength(source)) + extension));
            end

        end
    end

    methods (Static, Access = private)
        function box = largestRectangle(inside)
            %LARGESTRECTANGLE Largest rectangle that contains only true pixels.
            %
            % Syntax
            %   box = obj.largestRectangle(inside)
            %
            % Inputs
            %   inside - Logical image.
            %
            % Outputs
            %   box - [firstRow lastRow firstCol lastCol], [] if all pixels are false.

            arguments
                inside (:, :) logical
            end

            [h, w] = size(inside);
            inside = double(inside'); % one column per image row, to read memory in order
            box = [];
            largest = 0;
            height = zeros(1, w); left = zeros(1, w); right = zeros(1, w);

            % Largest rectangle of content that ends at each row
            for line = 1:h
                height = (height + 1) .* inside(:, line)'; % rows without background above each column

                for k = 1:w
                    left(k) = k;

                    while left(k) > 1 && height(k) <= height(left(k) - 1)
                        left(k) = left(left(k) - 1);
                    end
                end

                for k = w:-1:1
                    right(k) = k;

                    while right(k) < w && height(k) <= height(right(k) + 1)
                        right(k) = right(right(k) + 1);
                    end
                end

                [area, k] = max((right - left + 1) .* height);

                if area > largest
                    largest = area;
                    box = [line - height(k) + 1, line, left(k), right(k)];
                end
            end
        end
    end
end

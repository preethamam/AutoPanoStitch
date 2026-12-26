function [files, cropped] = savePanorama(input, panorama, annotated, projection, fileEnd)
    %SAVEPANORAMA Optionally crop a panorama and write its pictures to disk.
    %
    % Syntax
    %   [files, cropped] = savePanorama(input, panorama, annotated, projection, fileEnd)
    %
    % Inputs
    %   input       - Settings struct (see inputs.m). Uses output, files.saveFolder
    %                 (created if missing) and panorama.canvasColor.
    %   panorama    - RGB panorama.
    %   annotated   - Copy with image numbers or outlines, [] if there is none.
    %   projection  - Projection name, the start of the file names.
    %   fileEnd     - End of the file names: '_<cameraMotion>_<set>_<panorama>_<set name>'.
    %
    % Outputs
    %   files   - 1-by-F string array with the files written; empty if input.output.save is
    %             false. Their names are
    %               '<projection><fileEnd>.<ext>'
    %               '<projection>_cropped<fileEnd>.<ext>'
    %               '<projection>_annotated<fileEnd>.<ext>'
    %             <ext> is input.output.format.
    %   cropped - Cropped panorama, [] if input.output.crop is false.
    %
    % Notes
    %   - A panorama over 65500 pixels high or wide is saved as PNG instead of JPEG.
    %
    % See also: displayPanorama, panoramaCropper, writeJPEG, imwrite

    arguments
        input (1, 1) struct
        panorama (:, :, 3) {mustBeNumeric}
        annotated (:, :, :) {mustBeNumeric}
        projection {mustBeTextScalar}
        fileEnd {mustBeTextScalar}
    end

    files = strings(1, 0);
    cropped = [];
    timer = tic;

    if input.output.crop
        cropped = panoramaCropper(input, panorama);
        fprintf('Cropped %s panorama in : %f seconds\n', projection, toc(timer));
    end

    if ~input.output.save, return, end
    if ~isfolder(input.files.saveFolder), mkdir(input.files.saveFolder); end

    pictures = {panorama, cropped, annotated};
    kinds = ["", "_cropped", "_annotated"];

    for k = find(~cellfun(@isempty, pictures))
        files(end + 1) = writePanorama(input.output, pictures{k}, ...
            fullfile(input.files.saveFolder, projection + kinds(k) + fileEnd)); %#ok<AGROW>
    end

    fprintf('Crop and save time: %f seconds\n', toc(timer));
end

function file = writePanorama(output, panorama, fileName)
    %WRITEPANORAMA Save one image in the format output.format.
    %
    % Syntax
    %   file = writePanorama(output, panorama, fileName)
    %
    % Inputs
    %   output   - Struct input.output; uses format
    %              ('jpg' | 'png' | 'tif') and jpegQuality.
    %   panorama - Image to save.
    %   fileName - File name without extension.
    %
    % Outputs
    %   file - Name of the written file.

    arguments
        output (1, 1) struct
        panorama (:, :, :) {mustBeNumeric}
        fileName (1, :) char
    end

    format = validatestring(output.format, {'jpg', 'png', 'tif'}, 'savePanorama', 'input.output.format');

    if strcmp(format, 'jpg') && max(size(panorama, 1:2)) > 65500
        warning('savePanorama:TooLargeForJPEG', ...
            'JPEG files are limited to 65500 pixels per side; saving %s as PNG.', fileName);
        format = 'png';
    end

    file = [fileName '.' format];

    switch format
        case 'jpg'
            writeJPEG(panorama, file, output.jpegQuality);
        case 'png'
            imwrite(panorama, file);
        case 'tif'
            imwrite(panorama, file, 'Compression', 'lzw');
    end

end

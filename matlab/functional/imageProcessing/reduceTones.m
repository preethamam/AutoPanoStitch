function image = reduceTones(image, range)
    %REDUCETONES Reduce a 16-bit image to 8 bits.
    %
    % Syntax
    %   image = reduceTones(image, range)
    %
    % Inputs
    %   image - uint16 image.
    %   range - [low high] from toneRange. Smaller values become 0, larger ones 255.
    %
    % Outputs
    %   image - uint8 image of the same size.
    %
    % See also: toneRange

    arguments
        image uint16
        range (1, 2) double
    end

    span = range(2) - range(1);
    above = min(max((0:65535)' - range(1), 0), span);
    % Rounded with whole numbers, so that all versions of the program give the same
    table = uint8(floor((510 * above + span) / (2 * span)));
    image = reshape(table(double(image(:)) + 1), size(image));
end

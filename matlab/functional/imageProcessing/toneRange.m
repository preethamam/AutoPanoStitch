function range = toneRange(counts)
    %TONERANGE Brightness range of all 16-bit images of a set, which becomes 0 to 255.
    %
    % Syntax
    %   range = toneRange(counts)
    %
    % Description
    %   Scientific cameras often use a small part of the 65536 values. Dividing by 256
    %   would leave a few gray levels. The range leaves out the darkest and the
    %   brightest 0.1 % of the pixels. One range for the whole set keeps the images
    %   equally bright.
    %
    % Inputs
    %   counts - 65536 counts: how often each value 0 to 65535 occurs in the set.
    %
    % Outputs
    %   range - [low high]. The value low becomes 0 and high becomes 255.
    %
    % See also: reduceTones, loadImages

    arguments
        counts (65536, 1) double
    end

    below = cumsum(counts);
    low = find(1000 * below > below(end), 1) - 1;
    high = find(1000 * below >= 999 * below(end), 1) - 1;

    if high <= low % a single value
        low = min(low, 65534);
        high = low + 1;
    end

    range = [low, high];
end

classdef ToneRange
    %TONERANGE The brightness range of all 16-bit images of a set, which becomes 0 to 255.
    %
    % Syntax
    %   range = autopanostitch.images.ToneRange(low, high)
    %   range = autopanostitch.images.ToneRange.ofCounts(counts)
    %
    % Description
    %   Scientific cameras often use a small part of the 65536 values. Dividing by 256
    %   would leave a few gray levels. One range for the whole set keeps the images
    %   equally bright.
    %
    % See also: autopanostitch.images.ImageSet

    properties (SetAccess = private)
        % Value that becomes 0, like all smaller ones
        Low (1, 1) double = 0
        % Value that becomes 255, like all larger ones
        High (1, 1) double = 65535
    end

    methods
        function obj = ToneRange(low, high)
            %TONERANGE Create a range.
            %
            % Syntax
            %   obj = autopanostitch.images.ToneRange(low, high)
            %
            % Inputs
            %   low  - Value that becomes 0.
            %   high - Value that becomes 255; larger than low.
            %
            % Outputs
            %   obj - ToneRange object.

            arguments
                low (1, 1) double = 0
                high (1, 1) double {mustBeGreaterThan(high, low)} = 65535
            end

            obj.Low = low;
            obj.High = high;
        end

        function image = reduce(obj, image)
            %REDUCE Reduce a 16-bit image to 8 bits.
            %
            % Syntax
            %   image = obj.reduce(image)
            %
            % Inputs
            %   image - uint16 image.
            %
            % Outputs
            %   image - uint8 image of the same size.

            arguments
                obj (1, 1)
                image uint16
            end

            span = obj.High - obj.Low;
            above = min(max((0:65535)' - obj.Low, 0), span);
            % Rounded with whole numbers, so that all versions of the program give the same
            table = uint8(floor((510 * above + span) / (2 * span)));
            image = reshape(table(double(image(:)) + 1), size(image));
        end
    end

    methods (Static)
        function counts = count(image)
            %COUNT How often each value occurs in an image.
            %
            % Syntax
            %   counts = ToneRange.count(image)
            %
            % Inputs
            %   image - uint16 image.
            %
            % Outputs
            %   counts - 65536-by-1 counts of the values 0 to 65535.

            arguments
                image uint16
            end

            counts = accumarray(double(image(:)) + 1, 1, [65536, 1]);
        end

        function obj = ofCounts(counts)
            %OFCOUNTS Range without the darkest and the brightest 0.1 % of the pixels.
            %
            % Syntax
            %   obj = ToneRange.ofCounts(counts)
            %
            % Inputs
            %   counts - 65536-by-1 counts of the values in all images of the set.
            %
            % Outputs
            %   obj - ToneRange object.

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

            obj = autopanostitch.images.ToneRange(low, high);
        end
    end
end

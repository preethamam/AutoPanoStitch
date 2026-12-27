classdef NoSeamFinder < autopanostitch.SeamFinder
    %NOSEAMFINDER No seams: overlapping images are averaged.
    %
    % See also: autopanostitch.SeamFinder

    methods
        function seams = find(~, ~, ~, ~, ~, ~)
            %FIND No seams, see SeamFinder.

            seams = [];
        end
    end
end

classdef NoSeamFinder < autopanostitch.blending.SeamFinder
    %NOSEAMFINDER No seams: overlapping images are averaged.
    %
    % See also: autopanostitch.blending.SeamFinder

    methods
        function seams = find(~, ~, ~, ~, ~, ~)
            %FIND No seams.
            %
            % Syntax
            %   seams = obj.find(images, canvas, coverage, gains, useGPU)
            %
            % Inputs
            %   images, canvas, coverage, gains, useGPU - Not used here, see SeamFinder.
            %
            % Outputs
            %   seams - Always [].

            seams = [];
        end
    end
end

classdef (Abstract) SeamFinder
    %SEAMFINDER Chooses one image per pixel where images overlap.
    %
    % Syntax
    %   finder = autopanostitch.blending.SeamFinder.create(name, gains)
    %   seams = finder.find(images, canvas, coverage, gains, useGPU)
    %
    % See also: autopanostitch.blending.Blender, autopanostitch.settings.Blending

    methods (Abstract)
        % Choose the image that each canvas pixel shows.
        %
        % Inputs
        %   images   - Cell array of the source images
        %   canvas   - Canvas object
        %   coverage - Coverage object
        %   gains    - N-by-3 gains per image and color channel
        %   useGPU   - true: warp on the current GPU
        %
        % Outputs
        %   seams - Struct with the labels and block gains, [] without seams
        seams = find(obj, images, canvas, coverage, gains, useGPU)
    end

    methods (Static)
        function finder = create(name, gains)
            %CREATE Seam finder chosen by the setting Blending.SeamFinder.
            %
            % Syntax
            %   finder = SeamFinder.create(name, gains)
            %
            % Inputs
            %   name  - "graphcut" | "none".
            %   gains - Settings group Gains.
            %
            % Outputs
            %   finder - Object of a subclass.

            arguments
                name (1, 1) string {mustBeMember(name, ["graphcut", "none"])}
                gains (1, 1) autopanostitch.settings.Gains = autopanostitch.settings.Gains()
            end

            if name == "graphcut"
                finder = autopanostitch.blending.GraphCutSeamFinder(gains);
            else
                finder = autopanostitch.blending.NoSeamFinder();
            end
        end
    end
end

classdef (Abstract) BundleAdjuster
    %BUNDLEADJUSTER Finds the cameras of the panoramas from the matches.
    %
    % Syntax
    %   adjuster = autopanostitch.adjustment.BundleAdjuster.create(settings, log)
    %   panoramas = adjuster.adjustAll(images, links, components)
    %   [cameras, reference] = adjuster.adjust(links, keypoints, imageSizes)
    %
    % See also: autopanostitch.verification.ImageMatcher, autopanostitch.straightening.Straightener

    properties
        % Settings group Adjustment
        Settings (1, 1) autopanostitch.settings.Adjustment = autopanostitch.settings.Adjustment()
        % Messages
        Log (1, 1) autopanostitch.utils.MessageLog = autopanostitch.utils.MessageLog()
        % Number of images from which on the normal equations are sparse
        SparseFrom (1, 1) double {mustBePositive} = autopanostitch.adjustment.NormalEquations.SparseFrom
    end

    methods (Abstract)
        % Cameras of one panorama.
        %
        % Inputs
        %   links      - ImagePair array with indices into keypoints
        %   keypoints  - 1-by-N cell array of K-by-2 points
        %   imageSizes - N-by-3 sizes [height width channels]
        %
        % Outputs
        %   cameras   - 1-by-N Camera array
        %   reference - Reference image
        [cameras, reference] = adjust(obj, links, keypoints, imageSizes)
    end

    methods
        function obj = withLog(obj, log)
            %WITHLOG The same adjuster with another log.
            %
            % Syntax
            %   obj = obj.withLog(log)
            %
            % Inputs
            %   log - MessageLog object.
            %
            % Outputs
            %   obj - Adjuster that writes to the log.

            arguments
                obj (1, 1)
                log (1, 1) autopanostitch.utils.MessageLog
            end

            obj.Log = log;
        end

        function panoramas = adjustAll(obj, images, links, components)
            %ADJUSTALL Adjust every panorama of an image set.
            %
            % Syntax
            %   panoramas = obj.adjustAll(images, links, components)
            %
            % Description
            %   Images without links are skipped. Large enough panoramas are adjusted at
            %   the same time.
            %
            % Inputs
            %   images     - 1-by-N Image array. Uses Size and Keypoints.
            %   links      - ImagePair array from ImageMatcher.
            %   components - 1-by-N panorama number of each image.
            %
            % Outputs
            %   panoramas - 1-by-P Panorama array.

            arguments
                obj (1, 1)
                images (1, :) autopanostitch.images.Image
                links (1, :) autopanostitch.matching.ImagePair
                components (1, :) double {mustBeInteger, mustBePositive}
            end

            minParallel = 10; % images outside the largest panorama that outweigh sending the data
            panoramas = autopanostitch.Panorama.empty(1, 0);
            if isempty(links), warning('autopanostitch:BundleAdjuster:NoLinks', 'No images matched.'), end
            obj.Log.add('Found %i panorama images set(s).\n', max([components, 0]));

            for number = 1:max([components, 0])
                members = find(components == number);

                if isscalar(members)
                    obj.Log.add('Skipping bundle adjustment of image %d, which has no links.\n', members);
                    continue
                end

                panorama = autopanostitch.Panorama();
                panorama.Number = number;
                panorama.ImageIndices = members;
                panoramas(end + 1) = panorama; %#ok<AGROW>
            end

            count = numel(panoramas);
            if count == 0, return, end

            % Data of each panorama, with link indices into its members
            [ownLinks, keypoints, sizes] = deal(cell(1, count));

            for k = 1:count
                members = panoramas(k).ImageIndices;
                own = links(components([links.I]) == panoramas(k).Number);

                for p = 1:numel(own)
                    own(p).I = find(members == own(p).I);
                    own(p).J = find(members == own(p).J);
                end

                ownLinks{k} = own;
                keypoints{k} = {images(members).Keypoints};
                sizes{k} = vertcat(images(members).Size);
            end

            % Several panoramas at the same time, if they are large enough to gain from it
            [cameras, reference, text] = deal(cell(1, count));
            numImages = sort(arrayfun(@(p) numel(p.ImageIndices), panoramas), 'descend');

            if count > 1 && sum(numImages(2:end)) >= minParallel

                parfor k = 1:count
                    log = autopanostitch.utils.MessageLog();
                    [cameras{k}, reference{k}] = obj.withLog(log).adjust(ownLinks{k}, keypoints{k}, sizes{k}); %#ok<PFBNS>
                    text{k} = log.Text;
                end

                obj.Log.add('%s', [text{:}]);
            else

                for k = 1:count
                    [cameras{k}, reference{k}] = obj.adjust(ownLinks{k}, keypoints{k}, sizes{k});
                end
            end

            for k = 1:count
                panoramas(k).Cameras = cameras{k};
                panoramas(k).Reference = reference{k};
            end
        end
    end

    methods (Static)
        function adjuster = create(settings, log)
            %CREATE Adjuster chosen by the setting Panorama.CameraMotion.
            %
            % Syntax
            %   adjuster = BundleAdjuster.create(settings, log)
            %
            % Inputs
            %   settings - Settings object; uses Adjustment and Panorama.CameraMotion.
            %   log      - MessageLog object (default: a silent one).
            %
            % Outputs
            %   adjuster - Object of a subclass.

            arguments
                settings (1, 1) autopanostitch.Settings
                log (1, 1) autopanostitch.utils.MessageLog = autopanostitch.utils.MessageLog()
            end

            motion = settings.Panorama.CameraMotion;

            if ismember(motion, ["auto", "rotating"])
                adjuster = autopanostitch.adjustment.RotatingAdjuster(settings.Adjustment, motion == "auto");
            else
                adjuster = autopanostitch.adjustment.FlatAdjuster(settings.Adjustment, motion);
            end

            adjuster = adjuster.withLog(log);
        end
    end

    methods (Static, Access = protected)
        function [seed, counts] = bestConnected(pairs, N)
            %BESTCONNECTED Image with the most matches, and the match counts.
            %
            % Syntax
            %   [seed, counts] = obj.bestConnected(pairs, N)
            %
            % Inputs
            %   pairs - Struct array, see LinkGeometry.
            %   N     - Number of images.
            %
            % Outputs
            %   seed   - Image index.
            %   counts - N-by-N number of matches.

            arguments
                pairs (1, :) struct
                N (1, 1) double
            end

            counts = accumarray([[pairs.i, pairs.j]; [pairs.j, pairs.i]]', ...
                repmat(arrayfun(@(p) size(p.Ui, 1), pairs), 1, 2)', [N, N]);
            [~, seed] = max(sum(counts, 1));
        end
    end
end

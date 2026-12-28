classdef GlobalMatcher < autopanostitch.matching.FeatureMatcher
    %GLOBALMATCHER One nearest neighbor search over the features of all images.
    %
    % Syntax
    %   matcher = autopanostitch.matching.GlobalMatcher(settings)
    %
    % Description
    %   Uses the k-d trees of OpenCV through flannKnnMex, which needs the library
    %   opencv_world4120.dll. A match found from both images is listed twice.
    %
    % Inputs
    %   settings - Settings group Matching; uses K, BruteForce and MaxRatio.
    %
    % See also: autopanostitch.matching.FeatureMatcher, autopanostitch.matching.OpenCvLibrary

    properties (SetAccess = immutable)
        Settings (1, 1) autopanostitch.settings.Matching
    end

    methods
        function obj = GlobalMatcher(settings)
            arguments
                settings (1, 1) autopanostitch.settings.Matching = autopanostitch.settings.Matching()
            end

            obj.Settings = settings;
        end

        function pairs = match(obj, images)
            %MATCH Match all images at once, see FeatureMatcher.
            %
            % Syntax
            %   pairs = obj.match(images)
            %
            % Inputs
            %   images - 1-by-N Image array.
            %
            % Outputs
            %   pairs - 1-by-P ImagePair array.

            arguments
                obj (1, 1)
                images (1, :) autopanostitch.images.Image
            end

            N = numel(images);
            [i, j] = autopanostitch.matching.ImagePair.allPairs(N);
            matches = cell(1, numel(i));
            [pool, isBinary, counts] = obj.poolDescriptors({images.Descriptors});

            if N > 1 && ~isempty(pool)
                neighbors = obj.searchNeighbors(pool, isBinary);
                clear pool
                matches = obj.filterNeighbors(neighbors, counts, obj.Settings.MaxRatio, [i; j]');
            end

            pairs = autopanostitch.matching.ImagePair.fromLists(i, j, matches);
        end
    end

    methods (Access = private)
        function neighbors = searchNeighbors(obj, pool, isBinary)
            %SEARCHNEIGHBORS Nearest neighbors of every descriptor in the pool.
            %
            % Syntax
            %   neighbors = obj.searchNeighbors(pool, isBinary)
            %
            % Inputs
            %   pool     - F-by-D descriptors.
            %   isBinary - true for binary descriptors.
            %
            % Outputs
            %   neighbors - Struct with the F-by-k fields index and distance, nearest first.
            %               The index 0 marks a missing neighbor: hashing can find fewer
            %               than k.

            arguments
                obj (1, 1)
                pool (:, :) {mustBeNumeric}
                isBinary (1, 1) logical
            end

            if ~isBinary
                search = {'flann', 4, 32}; % KD-trees and checks
            elseif obj.Settings.BruteForce
                search = {'bf'};
            else
                search = {'flann'};
            end

            autopanostitch.matching.OpenCvLibrary.load();
            k = min(obj.Settings.K, size(pool, 1)); % FLANN stops with an error for more
            [index, distance] = flannKnnMex(pool, pool, k, search{:});
            neighbors = struct('index', index, 'distance', distance);
        end
    end

    methods (Static, Access = private)
        function [pool, isBinary, counts] = poolDescriptors(descriptors)
            %POOLDESCRIPTORS Put the descriptors of all images into one matrix.
            %
            % Syntax
            %   [pool, isBinary, counts] = obj.poolDescriptors(descriptors)
            %
            % Inputs
            %   descriptors - 1-by-N cell array of matrices or binaryFeatures objects.
            %
            % Outputs
            %   pool     - F-by-D matrix: uint8 for binary descriptors, otherwise single
            %              with rows of unit length.
            %   isBinary - true for binary descriptors.
            %   counts   - N-by-1 number of descriptors of each image.

            arguments
                descriptors (1, :) cell
            end

            isBinary = any(cellfun(@(d) isa(d, 'binaryFeatures'), descriptors));

            if isBinary
                for k = 1:numel(descriptors)
                    if isa(descriptors{k}, 'binaryFeatures')
                        descriptors{k} = descriptors{k}.Features;
                    else
                        descriptors{k} = uint8([]);
                    end
                end
            end

            counts = cellfun(@(d) size(d, 1), descriptors)';
            pool = vertcat(descriptors{counts > 0});

            if ~isBinary
                pool = single(pool);
                pool = pool ./ sqrt(sum(pool .^ 2, 2) + eps('single'));
            end

        end

        function matches = filterNeighbors(neighbors, counts, maxRatio, pairs)
            %FILTERNEIGHBORS Ratio test for all descriptors at once.
            %
            % Syntax
            %   matches = obj.filterNeighbors(neighbors, counts, maxRatio, pairs)
            %
            % Inputs
            %   neighbors - Struct from searchNeighbors.
            %   counts    - N-by-1 number of descriptors of each image.
            %   maxRatio  - Ratio threshold.
            %   pairs     - P-by-2 image pairs [i j] with i < j.
            %
            % Outputs
            %   matches - 1-by-P cell array of K-by-2 uint32 indices, [] without a match.

            arguments
                neighbors (1, 1) struct
                counts (:, 1) double
                maxRatio (1, 1) double
                pairs (:, 2) double
            end

            N = numel(counts); F = sum(counts);
            image = repelem((1:N)', counts);                                  % image of each descriptor
            local = uint32((1:F)' - repelem(cumsum(counts) - counts, counts)); % its index in that image

            % One row per neighbor, sorted by descriptor and distance
            k = size(neighbors.index, 2);
            query = repelem((1:F)', k);
            found = double(reshape(neighbors.index', [], 1));
            distance = reshape(neighbors.distance', [], 1);

            keep = found > 0; % hashing can find fewer than k neighbors
            query = query(keep); found = found(keep); distance = distance(keep);
            keep = image(found) ~= image(query);
            query = query(keep); found = found(keep); distance = distance(keep);

            % Compare each neighbor with the next one of the same descriptor
            pass = query(1:end - 1) == query(2:end) & ...
                distance(1:end - 1) ./ max(distance(2:end), eps('single')) <= maxRatio;
            query = query(pass); found = found(pass);

            % First match of a descriptor in each image
            [~, first] = unique([query, image(found)], 'rows', 'stable');
            query = query(first); found = found(first);

            % Sort the matches by image pair, in the order of the descriptors
            swap = image(query) > image(found);
            [query(swap), found(swap)] = deal(found(swap), query(swap));
            [~, pair] = ismember([image(query), image(found)], pairs, 'rows');
            [pair, order] = sort(pair);
            list = [local(query(order)), local(found(order))];

            matches = cell(1, size(pairs, 1));
            ends = cumsum(accumarray(pair, 1, [size(pairs, 1), 1]));
            starts = [0; ends(1:end - 1)] + 1;

            for p = find(ends >= starts)'
                matches{p} = list(starts(p):ends(p), :);
            end

        end
    end
end

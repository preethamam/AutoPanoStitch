classdef ImagePair
    %IMAGEPAIR Two images, their matches and, for a link, the homography.
    %
    % Syntax
    %   pairs = autopanostitch.matching.ImagePair.fromLists(i, j, matches)
    %
    % See also: autopanostitch.matching.FeatureMatcher, autopanostitch.verification.ImageMatcher

    properties
        % Image indices, I < J
        I (1, 1) double = 0
        J (1, 1) double = 0
        % M-by-2 feature indices [in image I, in image J]
        Matches (:, :) double = zeros(0, 2)
        % Homography from image J to image I; empty until the pair is verified
        H (:, :) double = []
    end

    methods
        function counts = matchCounts(pairs)
            %MATCHCOUNTS Number of matches of each pair.
            %
            % Syntax
            %   counts = pairs.matchCounts()
            %
            % Inputs
            %   pairs - 1-by-P ImagePair array.
            %
            % Outputs
            %   counts - 1-by-P number of matches.

            arguments
                pairs autopanostitch.matching.ImagePair
            end

            counts = reshape(arrayfun(@(p) size(p.Matches, 1), pairs), 1, []);
        end
    end

    methods (Static)
        function [i, j] = allPairs(numImages)
            %ALLPAIRS All pairs of N images in the order of the upper triangle.
            %
            % Syntax
            %   [i, j] = ImagePair.allPairs(numImages)
            %
            % Inputs
            %   numImages - Number of images N.
            %
            % Outputs
            %   i, j - 1-by-P image indices, i < j.

            arguments
                numImages (1, 1) double {mustBeInteger, mustBeNonnegative}
            end

            [i, j] = find(triu(true(numImages), 1));
            i = reshape(i, 1, []); j = reshape(j, 1, []);
        end

        function pairs = fromLists(i, j, matches)
            %FROMLISTS Create pairs from lists of indices and matches.
            %
            % Syntax
            %   pairs = ImagePair.fromLists(i, j, matches)
            %
            % Inputs
            %   i, j    - 1-by-P image indices.
            %   matches - 1-by-P cell array of M-by-2 feature indices.
            %
            % Outputs
            %   pairs - 1-by-P ImagePair array.

            arguments
                i (1, :) double
                j (1, :) double
                matches (1, :) cell
            end

            pairs = repmat(autopanostitch.matching.ImagePair(), 1, numel(i));

            for p = 1:numel(i)
                pairs(p).I = i(p); pairs(p).J = j(p);
                if ~isempty(matches{p}), pairs(p).Matches = matches{p}; end
            end
        end
    end
end

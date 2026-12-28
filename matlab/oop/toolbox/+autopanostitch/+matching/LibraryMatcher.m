classdef LibraryMatcher < autopanostitch.matching.PairwiseMatcher
    %LIBRARYMATCHER Pairwise matching with matchFeatures of MATLAB.
    %
    % Syntax
    %   matcher = autopanostitch.matching.LibraryMatcher(settings)
    %
    % Inputs
    %   settings - Settings group Matching.
    %
    % See also: autopanostitch.matching.FeatureMatcher, matchFeatures

    methods
        function obj = LibraryMatcher(settings)
            arguments
                settings (1, 1) autopanostitch.settings.Matching = autopanostitch.settings.Matching()
            end

            obj@autopanostitch.matching.PairwiseMatcher(settings);
        end

        function matches = matchDescriptors(obj, features1, features2, ~)
            %MATCHDESCRIPTORS Match the descriptors of two images.
            %
            % Syntax
            %   matches = obj.matchDescriptors(features1, features2, stream)
            %
            % Inputs
            %   features1, features2 - K-by-D matrices or binaryFeatures objects.
            %   stream               - Random numbers of the pair; not used here.
            %
            % Outputs
            %   matches - M-by-2 feature indices.

            arguments
                obj (1, 1)
                features1
                features2
                ~
            end

            matches = matchFeatures(features1, features2, 'Method', obj.Settings.Method, ...
                'MatchThreshold', obj.Settings.Threshold, 'MaxRatio', obj.Settings.MaxRatio, 'Unique', true);
        end
    end
end

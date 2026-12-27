classdef LibraryMatcher < autopanostitch.internal.PairwiseMatcher
    %LIBRARYMATCHER Pairwise matching with matchFeatures of MATLAB.
    %
    % See also: autopanostitch.FeatureMatcher, matchFeatures

    methods
        function obj = LibraryMatcher(settings)
            arguments
                settings (1, 1) autopanostitch.settings.Matching = autopanostitch.settings.Matching()
            end

            obj@autopanostitch.internal.PairwiseMatcher(settings);
        end

        function matches = matchDescriptors(obj, features1, features2, ~)
            %MATCHDESCRIPTORS Match the descriptors of two images.
            %
            % Syntax
            %   matches = obj.matchDescriptors(features1, features2)
            %
            % Inputs
            %   features1, features2 - K-by-D matrices or binaryFeatures objects.
            %
            % Outputs
            %   matches - M-by-2 feature indices.

            matches = matchFeatures(features1, features2, 'Method', obj.Settings.Method, ...
                'MatchThreshold', obj.Settings.Threshold, 'MaxRatio', obj.Settings.MaxRatio, 'Unique', true);
        end
    end
end

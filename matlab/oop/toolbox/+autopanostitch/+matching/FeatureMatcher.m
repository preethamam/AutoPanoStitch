classdef (Abstract) FeatureMatcher < handle
    %FEATUREMATCHER Finds putative matches between all images of a set.
    %
    % Syntax
    %   matcher = autopanostitch.matching.FeatureMatcher.create(settings)
    %   pairs = matcher.match(images)
    %
    % See also: autopanostitch.verification.ImageMatcher, autopanostitch.settings.Matching

    methods (Abstract)
        % Match all images.
        %
        % Inputs
        %   images - Image array with descriptors
        %
        % Outputs
        %   pairs - ImagePair array in the order of ImagePair.allPairs
        pairs = match(obj, images)
    end

    methods (Static)
        function matcher = create(settings)
            %CREATE Matcher chosen by the settings group Matching.
            %
            % Syntax
            %   matcher = FeatureMatcher.create(settings)
            %
            % Inputs
            %   settings - Settings object; uses Matching, Parallel.MaxGPUs and
            %              Verification.Seed.
            %
            % Outputs
            %   matcher - Object of a subclass.

            arguments
                settings (1, 1) autopanostitch.Settings
            end

            options = settings.Matching;

            if ~options.Pairwise
                matcher = autopanostitch.matching.GlobalMatcher(options);
                return
            end

            if options.UseMATLAB
                matcher = autopanostitch.matching.LibraryMatcher(options);
            else
                matcher = autopanostitch.matching.OwnMatcher(options, settings.Verification.Seed);
            end

            if options.UseGPU && options.UseMATLAB && autopanostitch.utils.Gpu.isAvailable()
                matcher = autopanostitch.matching.GpuMatcher(options, settings.Parallel.MaxGPUs, matcher);
            end
        end
    end
end

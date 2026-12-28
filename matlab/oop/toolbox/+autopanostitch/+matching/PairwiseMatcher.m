classdef (Abstract) PairwiseMatcher < autopanostitch.matching.FeatureMatcher
    %PAIRWISEMATCHER Matches every pair of images on the CPU, in parallel.
    %
    % Syntax
    %   obj@autopanostitch.matching.PairwiseMatcher(settings)
    %
    % Description
    %   Subclasses match the descriptors of one pair. Large descriptors reach the
    %   workers through a temporary file, not as copies.
    %
    % Inputs
    %   settings - Settings group Matching.
    %
    % See also: autopanostitch.matching.LibraryMatcher, autopanostitch.matching.OwnMatcher

    properties (SetAccess = immutable)
        Settings (1, 1) autopanostitch.settings.Matching
    end

    methods (Abstract)
        % Match the descriptors of two images.
        %
        % Inputs
        %   features1, features2 - K-by-D matrices or binaryFeatures objects
        %   stream               - Random numbers of the pair, see pairStream
        %
        % Outputs
        %   matches - M-by-2 feature indices
        matches = matchDescriptors(obj, features1, features2, stream)
    end

    methods
        function obj = PairwiseMatcher(settings)
            arguments
                settings (1, 1) autopanostitch.settings.Matching
            end

            obj.Settings = settings;
        end

        function pairs = match(obj, images)
            %MATCH Match all pairs of images, see FeatureMatcher.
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

            [i, j] = autopanostitch.matching.ImagePair.allPairs(numel(images));
            matches = cell(1, numel(i));

            if ~isempty(i)
                [source, removeFile] = obj.shareDescriptors({images.Descriptors}); %#ok<ASGLU>

                parfor p = 1:numel(i)
                    matches{p} = double(obj.matchDescriptors(obj.readDescriptors(source, i(p)), ...
                        obj.readDescriptors(source, j(p)), obj.pairStream(i(p), j(p)))); %#ok<PFBNS>
                end
            end

            pairs = autopanostitch.matching.ImagePair.fromLists(i, j, matches);
        end

        function stream = pairStream(~, i, j)
            %PAIRSTREAM Random numbers of a pair; [] for searches without any.
            %
            % Syntax
            %   stream = obj.pairStream(i, j)
            %
            % Inputs
            %   i, j - Image indices.
            %
            % Outputs
            %   stream - RandStream object or [].

            arguments
                ~
                i (1, 1) double %#ok<INUSA>
                j (1, 1) double %#ok<INUSA>
            end

            stream = [];
        end
    end

    methods (Static, Access = private)
        function [source, removeFile] = shareDescriptors(descriptors)
            %SHAREDESCRIPTORS Put the descriptors where all workers can read them.
            %
            % Syntax
            %   [source, removeFile] = obj.shareDescriptors(descriptors)
            %
            % Inputs
            %   descriptors - 1-by-N cell array, one descriptor set per image.
            %
            % Outputs
            %   source     - Struct for readDescriptors. The field file names the shared
            %                file; it is empty if the descriptors are passed on in the field
            %                sets (no process pool, binary features, or little data).
            %   removeFile - OnCleanup object that deletes the file, [] without a file.

            arguments
                descriptors (1, :) cell
            end

            minBytes = 2e7; % sending less than this is as fast
            source = struct('file', '', 'sets', {descriptors}, 'sizes', [], 'offsets', [], 'type', '');
            removeFile = [];
            type = class(descriptors{1});
            if ~ismember(type, {'single', 'double'}) || ~isa(gcp('nocreate'), 'parallel.ProcessPool'), return, end

            sizes = cell2mat(cellfun(@(d) size(d), descriptors', 'UniformOutput', false));
            bytes = prod(sizes, 2) * (4 + 4 * strcmp(type, 'double')); %#ok<STISA>
            if sum(bytes) < minBytes || ~all(cellfun(@(d) isa(d, type), descriptors)), return, end

            file = [tempname, '.bin'];
            id = fopen(file, 'w');
            if id < 0, return, end
            removeFile = onCleanup(@() delete(file));
            written = cellfun(@(d) fwrite(id, d, type), descriptors);
            fclose(id);
            if sum(written) ~= sum(prod(sizes, 2)), return, end % disk full

            source = struct('file', file, 'sets', {{}}, 'sizes', sizes, 'offsets', [0; cumsum(bytes(1:end - 1))], 'type', type);
        end

        function descriptors = readDescriptors(source, i)
            %READDESCRIPTORS Descriptors of one image.
            %
            % Syntax
            %   descriptors = obj.readDescriptors(source, i)
            %
            % Inputs
            %   source - Struct from shareDescriptors.
            %   i      - Image index.
            %
            % Outputs
            %   descriptors - Descriptor matrix or binaryFeatures object.

            arguments
                source (1, 1) struct
                i (1, 1) double {mustBeInteger, mustBePositive}
            end

            if isempty(source.file)
                descriptors = source.sets{i};
                return
            end

            id = fopen(source.file, 'r');
            if id < 0, error('autopanostitch:PairwiseMatcher:File', 'Cannot read %s.', source.file); end
            closeFile = onCleanup(@() fclose(id));
            fseek(id, source.offsets(i), 'bof');
            descriptors = fread(id, source.sizes(i, :), ['*', source.type]);
        end
    end
end

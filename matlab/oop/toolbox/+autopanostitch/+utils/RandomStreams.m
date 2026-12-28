classdef RandomStreams
    %RANDOMSTREAMS Random numbers that don't depend on the number of workers.

    methods (Static)
        function stream = forPair(seed, i, j)
            %FORPAIR Random number stream of an image pair.
            %
            % Syntax
            %   stream = RandomStreams.forPair(seed, i, j)
            %
            % Description
            %   Every pair has its own substream. The result is therefore the same with
            %   any number of workers and in any order.
            %
            % Inputs
            %   seed - Seed for the whole run.
            %   i, j - Image indices, i < j.
            %
            % Outputs
            %   stream - RandStream object.

            arguments
                seed (1, 1) double {mustBeInteger, mustBeNonnegative}
                i (1, 1) double {mustBeInteger, mustBePositive}
                j (1, 1) double {mustBeInteger, mustBePositive}
            end

            stream = RandStream('Threefry', 'Seed', seed);
            stream.Substream = i + (j - 1) * (j - 2) / 2; % number of the pair
        end
    end
end

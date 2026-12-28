classdef MatchViewer
    %MATCHVIEWER Figures of the matches and of the linked images.
    %
    % Syntax
    %   viewer = autopanostitch.output.MatchViewer()
    %
    % See also: autopanostitch.settings.Verification

    methods (Static)
        function showMatches(images, putative, links)
            %SHOWMATCHES Plot the putative and the inlier matches of every link.
            %
            % Syntax
            %   obj.showMatches(images, putative, links)
            %
            % Inputs
            %   images   - 1-by-N Image array.
            %   putative - ImagePair array of putative matches.
            %   links    - ImagePair array of accepted pairs.
            %
            % Notes
            %   The links are shown one after another in the same figure.

            arguments
                images (1, :) autopanostitch.images.Image
                putative (1, :) autopanostitch.matching.ImagePair
                links (1, :) autopanostitch.matching.ImagePair
            end

            figure('Name', 'Matches');

            for link = links
                first = images(link.I); second = images(link.J);
                pair = putative([putative.I] == link.I & [putative.J] == link.J);
                titles = {sprintf('Images %d and %d: putative matches', link.I, link.J), 'Inlier matches'};
                lists = {pair.Matches, link.Matches};

                for k = 1:2
                    subplot(2, 1, k);
                    showMatchedFeatures(first.Pixels, second.Pixels, first.Keypoints(lists{k}(:, 1), :), ...
                        second.Keypoints(lists{k}(:, 2), :), 'montage');
                    title(titles{k});
                end

                pause(1);
            end
        end

        function showGraph(links, N)
            %SHOWGRAPH Display the match counts and the graph of the linked images.
    %
    % Syntax
    %   viewer = autopanostitch.output.MatchViewer()
    %
    % See also: autopanostitch.settings.Verification
            %
            % Syntax
            %   obj.showGraph(links, N)
            %
            % Inputs
            %   links - ImagePair array of the accepted pairs.
            %   N     - Number of images.

            arguments
                links (1, :) autopanostitch.matching.ImagePair
                N (1, 1) double
            end

            matchGraph = autopanostitch.verification.ImageMatcher.linkGraph(links, N);
            figure('Name', 'Adjacency matrix');
            imagesc(full(adjacency(matchGraph, 'weighted')));
            axis equal tight;
            colormap jet;
            colorbar;
            title('Match counts');
            xlabel('Image j');
            ylabel('Image i');

            figure('Name', 'Graph view');
            plot(matchGraph);
            axis equal tight;
        end
    end
end

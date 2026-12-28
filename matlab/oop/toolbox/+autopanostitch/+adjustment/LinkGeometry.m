classdef LinkGeometry
    %LINKGEOMETRY Matched points and homographies of the links of one panorama.
    %
    % Description
    %   The bundle adjustment works on a struct array "pairs" with the fields i, j, H
    %   (from image j to image i) and Ui, Uj (M-by-2 matched points in both images).

    methods (Static)
        function pairs = pointPairs(links, keypoints)
            %POINTPAIRS Matched points of every link.
            %
            % Syntax
            %   pairs = LinkGeometry.pointPairs(links, keypoints)
            %
            % Inputs
            %   links     - 1-by-P ImagePair array with indices into keypoints.
            %   keypoints - 1-by-N cell array of K-by-2 points.
            %
            % Outputs
            %   pairs - 1-by-P struct array, see above.

            arguments
                links (1, :) autopanostitch.matching.ImagePair
                keypoints (1, :) cell
            end

            pairs = struct('i', {links.I}, 'j', {links.J}, 'H', {links.H}, ...
                'Ui', arrayfun(@(l) keypoints{l.I}(l.Matches(:, 1), :), links, 'UniformOutput', false), ...
                'Uj', arrayfun(@(l) keypoints{l.J}(l.Matches(:, 2), :), links, 'UniformOutput', false));
        end

        function H = homography(links, i, j)
            %HOMOGRAPHY Homography between two linked images, in either direction.
            %
            % Syntax
            %   H = obj.homography(links, i, j)
            %
            % Inputs
            %   links - Struct array with the fields i, j (i < j) and H (image j to image i).
            %   i, j  - Image indices, in any order.
            %
            % Outputs
            %   H - 3-by-3 homography that maps image j to image i; [] if they are not linked.

            arguments
                links (1, :) struct
                i (1, 1) double {mustBeInteger, mustBePositive}
                j (1, 1) double {mustBeInteger, mustBePositive}
            end

            H = [];
            link = links([links.i] == min(i, j) & [links.j] == max(i, j));
            if ~isempty(link), H = link.H; end
            if i > j, H = inv(H); end
        end

        function Hc = centered(H, sizeI, sizeJ)
            %CENTERED Move the origin of a homography to the image centers.
            %
            % Syntax
            %   Hc = obj.centered(H, sizeI, sizeJ)
            %
            % Inputs
            %   H     - 3-by-3 homography that maps points of image j to image i.
            %   sizeI - Size of image i, [height width ...].
            %   sizeJ - Size of image j, [height width ...].
            %
            % Outputs
            %   Hc - 3-by-3 homography between coordinates relative to the image centers.

            arguments
                H (3, 3) double
                sizeI (1, :) double {mustBePositive}
                sizeJ (1, :) double {mustBePositive}
            end

            toCenter = @(s) [1 0 s(2) / 2; 0 1 s(1) / 2; 0 0 1];
            Hc = toCenter(sizeI) \ H * toCenter(sizeJ);
        end
    end
end

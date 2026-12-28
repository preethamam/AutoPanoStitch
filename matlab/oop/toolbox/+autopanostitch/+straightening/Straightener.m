classdef Straightener
    %STRAIGHTENER Turns the panoramas of rotating cameras upright.
    %
    % Syntax
    %   straightener = autopanostitch.straightening.Straightener(settings, log)
    %   panoramas = straightener.straighten(panoramas)
    %
    % Inputs
    %   settings - Settings group Straightening.
    %   log      - MessageLog object (default: a silent one).
    %
    % See also: autopanostitch.adjustment.BundleAdjuster, autopanostitch.Panorama

    properties (SetAccess = immutable)
        Settings (1, 1) autopanostitch.settings.Straightening
        Log
    end

    methods
        function obj = Straightener(settings, log)
            arguments
                settings (1, 1) autopanostitch.settings.Straightening = autopanostitch.settings.Straightening()
                log (1, 1) autopanostitch.utils.MessageLog = autopanostitch.utils.MessageLog()
            end

            obj.Settings = settings;
            obj.Log = log;
        end

        function panoramas = straighten(obj, panoramas)
            %STRAIGHTEN Turn the cameras so that the panorama is upright.
            %
            % Syntax
            %   panoramas = obj.straighten(panoramas)
            %
            % Description
            %   Turns all cameras of a panorama by the same rotation. The direction in which
            %   the camera X-axes vary least is taken as "up", and the mean Z-axis gives the
            %   middle of the panorama. In vertical sweeps the X-axes are nearly constant and
            %   have no such direction. There, "up" is the mean Y-axis made orthogonal to the
            %   mean X-axis, which levels the average roll and centers the pitch.
            %
            % Inputs
            %               ([t1 t2 t3], limits in degrees of the angle between "up" and the
            %               world Y-axis) and maxRotation (degrees).
            %   panoramas - Struct array from recognizePanoramas. Uses number and cameras.
            %
            % Outputs
            %   panoramas - Same struct array with the new R of the cameras.
            %
            % Notes
            %   - "Up" points the same way as the camera Y-axes, which is down in the images.
            %   - Flat scenes are returned unchanged. So are panoramas whose up-angle lies
            %     between t1 and t3, or exceeds t2 while the rotation exceeds maxRotation.
            %   - If the mean Z-axis is parallel to "up", another axis is used. If this fails as
            %     well, the panorama is not rotated.

            arguments
                obj (1, 1)
                panoramas (1, :) autopanostitch.Panorama
            end

            options = obj.Settings;
            if ~options.Enabled, return, end

            for p = 1:numel(panoramas)
                cameras = panoramas(p).Cameras;
                if cameras(1).IsPlanar, continue, end % flat scenes have no rotation to straighten

                [S, up, sweep] = obj.uprightRotation(cat(3, cameras.R));
                rotation = acosd(max(-1, min(1, (trace(S) - 1) / 2)));
                upAngle = acosd(min(1, abs(up(2)))); % angle to the world Y-axis
                action = 'Applying';
                reason = '';

                if upAngle > options.UpAngles(1) && upAngle < options.UpAngles(3)
                    action = 'Skipping'; % "up" is nearly horizontal: tall or rotated on purpose
                elseif upAngle > options.UpAngles(2) && rotation > options.MaxRotation
                    action = 'Skipping';
                    reason = ', extreme distortion';
                end

                obj.Log.add('Connected Component %d: %s %s panorama straightening%s (rotation=%.1f°, up-angle=%.1f°)\n', ...
                    panoramas(p).Number, action, sweep, reason, rotation, upAngle);
                if strcmp(action, 'Skipping'), continue, end

                for k = 1:numel(cameras)
                    cameras(k).R = cameras(k).R * S;
                end

                panoramas(p).Cameras = cameras;
            end

        end
    end

    methods (Static, Access = private)
        function [S, up, sweep] = uprightRotation(R)
            %UPRIGHTROTATION World rotation that makes a panorama upright.
            %
            % Syntax
            %   [S, up, sweep] = obj.uprightRotation(R)
            %
            % Inputs
            %   R - 3x3xN rotations (world -> camera).
            %
            % Outputs
            %   S     - 3-by-3 world basis [x up z]; R * S are the upright rotations.
            %   up    - 3-by-1 up direction in the world.
            %   sweep - 'horizontal' (also grids and full loops) | 'vertical'.

            arguments
                R (3, 3, :) double
            end

            % Camera axes in world coordinates, one column per camera
            X = reshape(R(1, :, :), 3, []);
            Y = reshape(R(2, :, :), 3, []);
            forward = sum(reshape(R(3, :, :), 3, []), 2);
            meanX = mean(X, 2);
            meanY = mean(Y, 2);
            sweep = 'horizontal';

            [~, spreadX, V] = svd(X * X');
            up = V(:, end); % the X-axes vary least in this direction

            % The SVD leaves the sign of "up" open. It becomes the world Y-axis, so it
            % must point the same way as the average camera Y-axis (down in the images)
            avgY = meanY / norm(meanY);
            if dot(up, avgY) < 0, up = -up; end

            % Vertical sweep: the cameras pitch about their shared X-axis, so the X-axes
            % barely vary while the Y-axes fan out. The SVD "up" is then set by noise, so
            % build the frame from the mean X- and Y-axes instead. A yaw sweep always
            % spreads X at least as much as Y, so horizontal panoramas never enter this
            % branch.
            spreadY = svd(Y * Y');

            if spreadX(2, 2) < 0.1 * spreadY(2) && norm(meanY) > 0.1 && norm(meanX) > 0.1
                meanX = meanX / norm(meanX);
                upSweep = avgY - dot(avgY, meanX) * meanX;

                if norm(upSweep) > 0.1
                    up = upSweep / norm(upSweep);
                    forward = cross(meanX, up); % gives x = meanX below
                    sweep = 'vertical';
                end

            end

            % Orthonormal frame with Y = up
            S = eye(3);
            x = cross(up, forward);

            if norm(x) < eps % parallel: use another axis
                [~, k] = min(abs(up));
                x = cross(up, double((1:3)' == k));
            end

            x = x / norm(x);
            z = cross(x, up);
            if all(isfinite(z)) && norm(z) >= eps, S = [x, up, z / norm(z)]; end
        end
    end
end

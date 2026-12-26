function panoramas = straightening(input, panoramas)
    % STRAIGHTENING Align camera rotations so the panorama appears upright.
    %   panoramas = straightening(input, panoramas) computes a single global
    %   rotation per panorama so that it is visually upright. It derives an "up"
    %   direction from the distribution of camera X-axes and rotates all cameras
    %   of that panorama by the same world-frame transform.
    %
    %   Inputs
    %   - input: settings struct (see inputs.m). Uses input.straightening:
    %         enabled     - false returns the cameras unchanged.
    %         upAngles    - [t1 t2 t3] limits in degrees of the angle between
    %                       "up" and the world Y-axis.
    %         maxRotation - limit in degrees of the global rotation.
    %   - panoramas: struct array from recognizePanoramas. Uses number and cameras,
    %       with the camera fields:
    %         R        - 3x3 rotation matrix (world -> camera).
    %         isPlanar - true for flat scenes, which are returned unchanged.
    %
    %   Output
    %   - panoramas: same struct array with the updated R of the cameras.
    %
    %   Method (high-level)
    %   - Collect each camera's X-axis in world coords (row 1 of R). Find the
    %     least-variation direction via SVD; treat this as "up". Average Z-axes to
    %     get a dominant horizontal direction, then build an orthonormal world
    %     basis S = [x up z] and replace the rotation R of every camera by R*S.
    %   - "up" is the Y-axis of the straightened world. It points the same way as
    %     the camera Y-axes, which is down in the images.
    %   - Vertical sweeps (X-axes nearly constant, Y-axes fanned out) have no
    %     well-defined least-variation direction. For these, "up" comes from
    %     the mean Y-axis made orthogonal to the mean X-axis, which levels the
    %     average roll and centers the pitch.
    %
    %   Notes
    %   - If the averaged Z-axis is parallel to the up direction, another axis is
    %     used to avoid zero-norm cross products; if this also fails, the
    %     panorama is not rotated.
    %   - The cameras are left unchanged when the up-angle lies between t1 and
    %     t3, or when it exceeds t2 and the rotation exceeds maxRotation.
    %
    %   See also recognizePanoramas, svd, cross

    arguments
        input (1, 1) struct
        panoramas (1, :) struct
    end

    options = input.straightening;
    if ~options.enabled, return, end

    for p = 1:numel(panoramas)
        cameras = panoramas(p).cameras;
        if cameras(1).isPlanar, continue, end % flat scenes have no rotation to straighten

        [S, up, sweep] = uprightRotation(cat(3, cameras.R));
        rotation = acosd(max(-1, min(1, (trace(S) - 1) / 2)));
        upAngle = acosd(min(1, abs(up(2)))); % angle to the world Y-axis
        action = 'Applying';
        reason = '';

        if upAngle > options.upAngles(1) && upAngle < options.upAngles(3)
            action = 'Skipping'; % "up" is nearly horizontal: tall or rotated on purpose
        elseif upAngle > options.upAngles(2) && rotation > options.maxRotation
            action = 'Skipping';
            reason = ', extreme distortion';
        end

        fprintf('Connected Component %d: %s %s panorama straightening%s (rotation=%.1f°, up-angle=%.1f°)\n', ...
            panoramas(p).number, action, sweep, reason, rotation, upAngle);
        if strcmp(action, 'Skipping'), continue, end

        for k = 1:numel(cameras)
            cameras(k).R = cameras(k).R * S;
        end

        panoramas(p).cameras = cameras;
    end

end

function [S, up, sweep] = uprightRotation(R)
    % UPRIGHTROTATION World rotation that makes a panorama upright.
    %   [S, up, sweep] = uprightRotation(R)
    %
    % Inputs
    %   R - 3x3xN rotations (world -> camera)
    %
    % Outputs
    %   S     - 3x3 world basis [x up z]; R * S are the upright rotations
    %   up    - 3x1 up direction in the world
    %   sweep - 'horizontal' (also grids and full loops) | 'vertical'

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

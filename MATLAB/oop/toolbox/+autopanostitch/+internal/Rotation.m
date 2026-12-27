classdef Rotation
    %ROTATION Formulas for 3-by-3 rotation matrices.

    methods (Static)
        function R = nearest(M)
            %NEAREST Nearest proper rotation of a 3-by-3 matrix.
            %
            % Syntax
            %   R = obj.nearest(M)
            %
            % Inputs
            %   M - 3-by-3 matrix.
            %
            % Outputs
            %   R - Closest rotation matrix, det(R) = +1.

            arguments
                M (3, 3) double {mustBeFinite}
            end

            [U, ~, V] = svd(M);
            R = U * diag([1, 1, sign(det(U * V'))]) * V';
        end

        function w = toVector(R)
            %TOVECTOR Rotation vector of a rotation matrix.
            %
            % Syntax
            %   w = obj.toVector(R)
            %
            % Description
            %   Returns theta with expm([theta]x) = R, |theta| <= pi.
            %
            % Inputs
            %   R - 3-by-3 rotation matrix.
            %
            % Outputs
            %   w - 3-by-1 rotation vector (radians).

            arguments
                R (3, 3) double
            end

            c = max(min((trace(R) - 1) / 2, 1), -1);
            a = acos(c);
            v = [R(3,2) - R(2,3); R(1,3) - R(3,1); R(2,1) - R(1,2)];
            if a < 1e-8
                w = v / 2;
            elseif pi - a < 1e-6
                % near pi: axis from the symmetric part (R + I has columns along the axis)
                [~, k] = max(diag(R));
                u = R(:, k) + double((1:3)' == k);
                w = a * u / norm(u);
                if dot(w, v) < 0, w = -w; end
            else
                w = a / (2 * sin(a)) * v;
            end
        end

        function R = fromVector(w)
            %FROMVECTOR Rotation matrix of a rotation vector (Rodrigues formula).
            %
            % Syntax
            %   R = obj.fromVector(w)
            %
            % Description
            %   Returns expm([w]x).
            %
            % Inputs
            %   w - 3-by-1 rotation vector (radians).
            %
            % Outputs
            %   R - 3-by-3 rotation matrix.

            arguments
                w (3, 1) double
            end

            a = norm(w);
            if a < 1e-12
                R = eye(3) + [0 -w(3) w(2); w(3) 0 -w(1); -w(2) w(1) 0];
                [U, ~, V] = svd(R); R = U * V.';
                return
            end
            k = w / a;
            K = [0 -k(3) k(2); k(3) 0 -k(1); -k(2) k(1) 0];
            R = eye(3) + sin(a) * K + (1 - cos(a)) * (K * K);
        end
    end
end

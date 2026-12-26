function [xLimitsOut, yLimitsOut] = outputLimitsScratch(tform, xLimitsIn, yLimitsIn, varargin)
    %OUTPUTLIMITSSCRATCH Bounding box of a rectangle after a 2-D transform.
    %
    % Syntax
    %   [xLimitsOut, yLimitsOut] = outputLimitsScratch(tform, xLimitsIn, yLimitsIn)
    %   [xLimitsOut, yLimitsOut] = outputLimitsScratch(..., Name, Value)
    %
    % Inputs
    %   tform     - Transform: a 3-by-3 matrix for column vectors, H * [x; y; 1], a
    %               struct with such a matrix in the field T, a struct with a function
    %               handle in the field forward, or a function handle, either
    %               UV = f(XY) with N-by-2 points or [u, v] = f(x, y).
    %   xLimitsIn - [xmin xmax] of the rectangle.
    %   yLimitsIn - [ymin ymax] of the rectangle.
    %
    % Name-Value Arguments
    %   NumSamplesPerEdge - Points on each edge (default 2, the corners). Use more, for
    %                       example 32, for transforms that bend lines.
    %   IgnoreNaN         - true (default): ignore points that are not finite.
    %
    % Outputs
    %   xLimitsOut - [xmin xmax] of the transformed rectangle.
    %   yLimitsOut - [ymin ymax] of the transformed rectangle. Both are [NaN NaN] if no
    %                point is finite.
    %
    % See also: panoramaCanvas, outputLimits

    % Argument validation (declared immediately below the function help)
    arguments
        tform {mustBeA(tform, {'numeric', 'struct', 'function_handle'})}
        xLimitsIn (1, 2) double
        yLimitsIn (1, 2) double
    end

    arguments (Repeating)
        varargin
    end

    p = inputParser;
    p.addParameter('NumSamplesPerEdge', 2, @(n)isnumeric(n) && isscalar(n) && n >= 2);
    p.addParameter('IgnoreNaN', true, @(b)islogical(b) && isscalar(b));
    p.parse(varargin{:});
    Ns = max(2, round(p.Results.NumSamplesPerEdge));
    ignoreNaN = p.Results.IgnoreNaN;

    % --- build sampled rectangle boundary (clockwise) ---
    xmin = xLimitsIn(1); xmax = xLimitsIn(2);
    ymin = yLimitsIn(1); ymax = yLimitsIn(2);

    tx = linspace(xmin, xmax, Ns).';
    ty = linspace(ymin, ymax, Ns).';

    % edges: top, right, bottom, left (avoid duplicating corner points)
    top = [tx, repmat(ymin, Ns, 1)];
    right = [repmat(xmax, Ns - 1, 1), ty(2:end)];
    bottom = [flipud(tx(1:end - 1)), repmat(ymax, Ns - 1, 1)];
    left = [repmat(xmin, Ns - 2, 1), flipud(ty(2:end - 1))];

    XY = [top; right; bottom; left]; % M×2

    % --- resolve forward transformer ---
    fwd = resolveForward(tform);

    % --- apply transform (supports either (xy) or (x,y) style) ---
    try
        UV = fwd(XY);
    catch
        % Try calling as (x,y) -> (u,v) vectors
        [u, v] = fwd(XY(:, 1), XY(:, 2));
        UV = [u(:), v(:)];
    end

    % --- clean & bounds ---
    if ignoreNaN
        bad = any(~isfinite(UV), 2);
        UV = UV(~bad, :);
    end

    if isempty(UV)
        xLimitsOut = [NaN NaN];
        yLimitsOut = [NaN NaN];
        return;
    end

    xLimitsOut = [min(UV(:, 1)), max(UV(:, 1))];
    yLimitsOut = [min(UV(:, 2)), max(UV(:, 2))];
end

function fwd = resolveForward(tform)
    %RESOLVEFORWARD Create forward mapping handle from various tform types.
    %
    % Syntax
    %   fwd = resolveForward(tform)
    %
    % Inputs
    %   tform - Transform specification. Supported forms:
    %           * numeric 3-by-3 matrix H
    %           * struct with field .T (3-by-3 matrix)
    %           * struct with field .forward (function handle)
    %           * function handle that maps either XY (N×2) -> N×2 or (x,y)->(u,v).
    %
    % Outputs
    %   fwd - Function handle with signature `UV = fwd(XY)` returning N×2 numeric.

    arguments
        tform {mustBeA(tform, {'numeric', 'struct', 'function_handle'})}
    end

    if isa(tform, 'function_handle')
        fwd = @(XY) callForward(tform, XY);
        return;
    end

    if isstruct(tform)

        if isfield(tform, 'forward') && isa(tform.forward, 'function_handle')
            fwd = @(XY) callForward(tform.forward, XY);
            return;
        elseif isfield(tform, 'T') && isnumeric(tform.T) && all(size(tform.T) == [3 3])
            H = double(tform.T);
            fwd = @(XY) applyH(H, XY);
            return;
        end

    end

    if isnumeric(tform) && all(size(tform) == [3 3])
        H = double(tform);
        fwd = @(XY) applyH(H, XY);
        return;
    end

    error('outputLimits:UnsupportedTform', ...
        ['Unsupported tform. Provide a 3x3 matrix, a struct with .T, ', ...
     'a struct with .forward, or a function handle.']);
end

function UV = callForward(fun, XY)
    %CALLFORWARD Robustly call a forward mapping function.
    %
    % Syntax
    %   UV = callForward(fun, XY)
    %
    % Inputs
    %     fun - function handle mapping XY or (x,y) to outputs
    %     XY  - N×2 array of [x y] points.
    %
    % Outputs
    %     UV  - N×2 array of mapped [u v] points.

    arguments
        fun function_handle
        XY (:,2) double
    end
    try
        UV = fun(XY);

        if ~isnumeric(UV) || size(UV, 2) ~= 2
            error('bad');
        end

    catch
        [u, v] = fun(XY(:, 1), XY(:, 2));
        UV = [u(:), v(:)];
    end

end

function UV = applyH(H, XY)
    %APPLYH Apply a 3-by-3 homogeneous matrix to 2-D points (perspective divide).
    %
    % Syntax
    %   UV = applyH(H, XY)
    %
    % Inputs
    %     H  - 3×3 numeric homography matrix
    %     XY - N×2 array of [x y] points (column: x then y).
    %
    % Outputs
    %     UV - N×2 array of mapped [u v] points after homogeneous divide.

    arguments
        H (3,3) double
        XY (:,2) double
    end
    W = H * [XY.'; ones(1, size(XY, 1))];
    UV = [W(1, :) ./ W(3, :); W(2, :) ./ W(3, :)].';
end

function tests = testRendering
    %TESTRENDERING Tests of the canvas, the blending and the annotations.
    tests = functiontests(localfunctions);
end

function setupOnce(testCase)
    % Five overlapping images of a rotating camera, with smooth random content
    rng(4);
    [cameras, sizes] = syntheticScene(-30:15:30, 500, [300 400]);
    testCase.TestData.cameras = cameras;
    testCase.TestData.sizes = sizes;
    testCase.TestData.images = arrayfun(@(~) imresize(uint8(60 + 130 * rand(20, 27, 3)), [300 400]), ...
        1:5, 'UniformOutput', false);
end

function testAllProjections(testCase)
    % Every projection gives a filled panorama of a sensible size
    d = testCase.TestData;

    for name = projectionNames()
        panorama = quietly(@() renderPanorama(d.images, d.sizes, d.cameras, name, 3, struct('fPan', 200)));
        verifyClass(testCase, panorama, 'uint8');
        verifyGreaterThan(testCase, min(size(panorama, 1:2)), 50, name);
        verifyGreaterThan(testCase, mean(any(panorama > 0, 3), 'all'), 0.4, name);
    end

end

function testForwardAndInverseFormulas(testCase)
    % A pixel of the canvas shows the image point that is projected to it
    d = testCase.TestData; N = 5;
    [x, y] = meshgrid(1:400, 1:300);
    ramp = single(cat(3, x / 400, y / 300, 0 * x));
    opts = struct('fPan', 200, 'anglePower', 1, 'margin', 0.01, 'pixelPad', 24, 'robustPct', [1 99], ...
        'uvAbsCap', 8, 'autoRef', true, 'planarView', 'center', 'planarVertStretch', Inf, 'planarWideAction', 'warn');

    for name = unique(arrayfun(@(n) string(baseProjection(n)), projectionNames()))
        canvas = panoramaCanvas(d.cameras, d.sizes, char(name), 3, opts);
        rgb = gather(warpToCanvas(ramp, canvas, N, 1:canvas.size(2), 1:canvas.size(1), 'UseGPU', false));

        for point = [100 200 300; 80 150 220]
            [a, b] = raysToSurface(canvas.toImage(:, :, N) \ [point; 1], canvas.surface, canvas.limit);
            if canvas.transposed, [a, b] = deal(b, a); end
            col = round((a - canvas.origin(1)) * canvas.scale(1) + 1);
            row = round((b - canvas.origin(2)) * canvas.scale(2) + 1);
            verifyEqual(testCase, squeeze(rgb(row, col, 1:2))' .* [400 300], single(point'), 'AbsTol', single(4), name);
        end

    end

end

function testTileSizeKeepsPixels(testCase)
    % Tiles and the number of GPUs must not change the panorama
    d = testCase.TestData;

    for method = ["graphcut", "none"]
        opts = struct('fPan', 500, 'blending', 'multiband', 'seamFinder', char(method), 'tileSize', 4096);
        whole = quietly(@() renderPanorama(d.images, d.sizes, d.cameras, 'cylindrical', 3, opts));
        opts.tileSize = 200;
        tiled = quietly(@() renderPanorama(d.images, d.sizes, d.cameras, 'cylindrical', 3, opts));
        verifyEqual(testCase, tiled, whole, method);
    end

end

function testCPUEqualsGPU(testCase)
    % Without a GPU, the panorama is nearly the same
    assumeGreaterThan(testCase, gpuDeviceCount, 0);
    d = testCase.TestData;
    opts = struct('fPan', 300, 'seamFinder', 'none');
    onGPU = quietly(@() renderPanorama(d.images, d.sizes, d.cameras, 'spherical', 3, opts));
    opts.useGPU = false;
    onCPU = quietly(@() renderPanorama(d.images, d.sizes, d.cameras, 'spherical', 3, opts));
    verifyEqual(testCase, onCPU, onGPU, 'AbsTol', uint8(2));
end

function testAnnotations(testCase)
    % Outlines and numbers are drawn, and the rest of the panorama is kept
    d = testCase.TestData;
    opts = struct('fPan', 500, 'showPanoramaImgsNums', true, 'showCropBoundingBox', true);
    [panorama, annotated] = quietly(@() renderPanorama(d.images, d.sizes, d.cameras, 'cylindrical', 3, opts));
    changed = mean(any(panorama ~= annotated, 3), 'all');
    verifySize(testCase, annotated, size(panorama));
    verifyGreaterThan(testCase, changed, 0.01);
    verifyLessThan(testCase, changed, 0.3);
end

function varargout = quietly(task)
    % QUIETLY Run a function without its messages.
    [~, varargout{1:max(1, nargout)}] = evalc('task()');
end

%% Inputs
%--------------------------------------------------------------------------
% All settings are fields of the struct input, grouped by stage:
%   files, parallel, images, features, matching, verification, adjustment,
%   straightening, panorama, gains, blending, output

%% Files
%--------------------------------------------------------------------------
% Folder that holds one subfolder of images per panorama set
if ismac
    % Code to run on Mac platform
    input.files.imageFolder = '../../../../../../../../Team Work/Team CrackSTITCH/Datasets/Generic';
elseif isunix
    % Code to run on Linux platform
    input.files.imageFolder = '../../../../../../../../Team Work/Team CrackSTITCH/Datasets/Generic';
elseif ispc
    % Code to run on Windows platform
    input.files.imageFolder = '..\..\..\..\..\..\..\Team Work\Team CrackSTITCH\Datasets\Generic';
else
    disp('Platform not supported')
end

input.files.subfolder = '';                             % Folder inside imageFolder that holds the image sets | '' - imageFolder itself
input.files.setList = '';                               % Text file with one folder per line, inside imageFolder or complete | '' - all folders
input.files.saveFolder = '..\..\..\..\..\..\..\Team Work\Team CrackSTITCH\Results\AutoPanoStitch\MATLAB Functional Program\Spherical 1 - MyTforms Maxmatches 500 MaxIter 100 Fglobal';
input.files.writeLog = true;                            % Write command window output to log.txt: true | false

%% Parallel computing
%--------------------------------------------------------------------------
input.parallel.numWorkers = str2double(getenv('NUMBER_OF_PROCESSORS')); % Number of parallel workers; limited to the size of the 'Processes' profile
input.parallel.poolType = 'processes';                  % 'processes' | 'threads' (MATLAB's SIFT does not run on threads)
input.parallel.imageSets = 'auto';                           % Image sets stitched at the same time: 1 - one after another
                                                        % 'auto' - two per GPU if the RAM allows | N - up to N sets
input.parallel.largeSet = 10;                           % Sets with more images are always stitched alone, with all workers
input.parallel.maxGPUs = Inf;                           % Largest number of GPUs that work together | Inf - all | 1 - one GPU
                                                        % Only large jobs (matching, panoramas) use several GPUs; the result is the same

%% Images
%--------------------------------------------------------------------------
input.images.autoOrientation = true;                    % Detect and fix image orientation based on EXIF data: true | false
input.images.maxHeight = 800;                           % Largest image height for the alignment in pixels | Inf - no limit (full size images)
input.images.maxWidth = 800;                            % Largest image width for the alignment in pixels | Inf - no limit (full size images)
                                                        % Larger images are reduced to fit both; both Inf - original size

%% Feature extraction
%--------------------------------------------------------------------------
% SIFT recommended as you get large number of consistent features
input.features.detector = 'SIFT';                       % 'SIFT' | 'vl_SIFT' | 'HARRIS' | 'FAST' | 'SURF' | 'BRISK' | 'ORB' | 'KAZE'
                                                        % Non-binary: 'SIFT' | 'vl_SIFT' | 'SURF' | 'KAZE'
                                                        % Binary: 'HARRIS' | 'FAST' | 'BRISK' | 'ORB'
input.features.sigma = 1.6;                             % Sigma of the Gaussian (1.4142135623) -- SIFT only
input.features.layersInOctave = 4;                      % Number of layers in each octave -- SIFT only
input.features.contrastThreshold = 0.00133;             % Contrast threshold for selecting the strongest features,
                                                        % specified as a non-negative scalar in the range [0,1].
                                                        % The threshold is used to filter out weak features in
                                                        % low-contrast regions of the image. -- SIFT only
input.features.edgeThreshold = 6;                       % Edge threshold, specified as a non-negative scalar greater than or equal to 1.
                                                        % The threshold is used to filter out unstable edge-like features  -- SIFT only

%% Feature matching
%--------------------------------------------------------------------------
input.matching.pairwise = false;                         % true - match features by pairwise images | false - globally (needs opencv_world4120.dll)
input.matching.maxRatio = 0.6;                          % Ratio test, in the range (0,1]
% Pairwise matching only
input.matching.useMATLAB = true;                        % true - MATLAB's matchFeatures (very fast) | false - matchFeaturesScratch
input.matching.useGPU = true;                           % true - compare all features on the GPUs (exact, repeatable)
                                                        % false, no GPU or binary features - method below on the CPU
input.matching.method = 'Approximate';                  % 'Exhaustive' | 'Approximate'
input.matching.nearestNeighbor = 'subsetpdist2';        % Nearest neighbor search of matchFeaturesScratch: 'pca2nn' | 'subsetpdist2' | 'kdtree'
                                                        % Speed: fast | slow | fast (super slow without its MEX function, which is compiled for 64-bit Windows)
                                                        % Accuracy: ordinary | very accurate | accurate (best-bin-first search of Lowe, misses 1-3% of the matches)
input.matching.threshold = 1.5;                         % Largest distance of a match in percent, in the range (0, 100]
                                                        % Depends on binary and non-binary features.
                                                        % Increase this to >= 10 for binary features
% Global matching only
input.matching.k = 10;                                  % Neighbors per feature. Brown-Lowe uses k=4 (use many for some similar looking grayscale images)
input.matching.bruteForce = false;                      % Brute-force matcher for the binary features: true | false

%% Image matching (verification of the image pairs)
%--------------------------------------------------------------------------
input.verification.useMATLAB = false;                   % true - MATLAB's estgeotform2d | false - method below
input.verification.method = 'ransac';                   % 'ransac' | 'mlesac'. Both give consistent matches.
input.verification.maxCandidates = 6;                   % Potential image matches per image (Brown-Lowe use m = 6)
input.verification.maxTrials = 1000;                    % RANSAC/MLESAC maximum iterations
input.verification.maxDistance = 3.5;                   % Maximum distance (pixels) increase this to get more matches.
                                                        % For large image RANSAC/MLESAC requires maxDistance 1-3+ pixels
                                                        % more than the default value of 3.5 pixels.
input.verification.confidence = 99.9;                   % Inlier confidence [0, 100]
input.verification.showGraph = false;                   % Display image matching graph
input.verification.showMatches = false;                 % Display the matches of all linked image pairs, one after another

%% Bundle adjustment
%--------------------------------------------------------------------------
input.adjustment.maxIterations = 100;                   % Maximum Levenberg-Marquardt iterations
input.adjustment.lambda = 1e-3;                         % Initial damping factor for LM
input.adjustment.huberSigma = 2.0;                      % Huber loss function standard deviation
input.adjustment.maxMatches = 500;                      % Maximum matches to consider per image pair
                                                        % 300 to 500 (500 sweet spot) | Inf for all
input.adjustment.oneDirection = false;                  % false - two-directional residuals | true - one-directional residuals
input.adjustment.focalMethod = 'shumSzeliskiOneHPaper'; % 'wConstraint' (higher sometimes)
                                                        % 'shumSzeliskiOneHPaper' (stable)
input.adjustment.verbose = false;                       % true - display LM iterations | false - silent
input.adjustment.verboseInit = false;                   % true - display initialize R, K and f module outputs | false - silent

%% Panorama straightening
%--------------------------------------------------------------------------
input.straightening.enabled = true;                     % true = auto mode | false = off
input.straightening.upAngles = [60, 60, 105];           % Up angle thresholds
input.straightening.maxRotation = 90;                   % Rotation angle threshold

%% Panorama: camera motion, projection and size
%--------------------------------------------------------------------------
input.panorama.cameraMotion = 'auto';                   % How the camera moved between the images:
                                                        % 'auto'              - rotating, or the best of the four flat motions if a flat scan is detected
                                                        % 'rotating'          - camera turns on the spot (3 angles and focal length)
                                                        %                       (perspective: use with projection = "planar")
                                                        % 'planar'            - also Similarity. Flat scene: shift, rotation and scale (collage)
                                                        % 'planarSkew'        - also Affine. As 'planar', with skew and unequal scale
                                                        % 'planarPerspective' - also Projective, Homography. As 'planarSkew', with perspective (camera tilts)
                                                        % 'translation'       - also Shift only. Flat scene: images are moved, not changed (reposition)
                                                        % The four flat motions ignore the projection and straightening
input.panorama.projection = "auto";                     % How the panorama of a rotating camera is drawn:
                                                        % "auto"                  - chosen from the angles that the images cover: planar up to
                                                        %                           45 deg from the center in each direction, cylindrical if wider,
                                                        %                           spherical if also over 45 deg above or below the horizon
                                                        % "all"                   - every projection below, one file each; a flat scan is saved once
                                                        % "planar"                - also Perspective, Rectilinear. Straight lines stay straight; below 180 deg
                                                        % "cylindrical"           - wide panoramas, up to 360 deg
                                                        % "spherical"             - also Equirectangular. Wide and tall panoramas, up to 360 x 180 deg
                                                        % "equirectangular"       - same picture as "spherical"
                                                        % "stereographic"         - round, seen from an input image; below 360 deg
                                                        % "mercator"              - wide and tall panoramas, up to 85 deg above and below the horizon
                                                        % "vedutismo"             - also Panini. Streets and interiors, up to 240 deg; vertical lines stay straight
                                                        % "fisheye"               - also Full frame fisheye. Round, up to 360 deg
                                                        % "orthographic"          - globe, up to 180 deg
                                                        % "transverseCylindrical" - tall panoramas, up to 160 deg wide
                                                        % "transverseSpherical"   - also Transverse equirectangular. Tall panoramas, up to 180 deg wide
                                                        % "transverseMercator"    - tall panoramas, up to 170 deg wide
                                                        % "transverseVedutismo"   - also Transverse Panini. Towers; horizontal lines stay straight
                                                        % "circularFisheye"       - also Circular fisheye. Same picture as "fisheye"
                                                        % "stereographicDown"     - also Stereographic down. Looking straight down
                                                        % "littlePlanet"          - also Little Planet, 300 deg Stereographic. Same picture as "stereographicDown"
                                                        % "cubeFace"              - also Cube face, 90 deg Rectilinear. Same picture as "planar"
                                                        % "fullSphere"            - also 360 x 180 deg Equirectangular. Same picture as "spherical"
                                                        % Several at once: ["planar", "cylindrical", "spherical"]
input.panorama.fullSize = false;                        % Images used for the panorama: true - original images, full size
                                                        % false - reduced images, small and fast
input.panorama.scale = 100;                             % Panorama size in percent of the full size (1 - 100)
input.panorama.maxWidth = Inf;                          % Largest panorama width in pixels | Inf - no limit
input.panorama.maxHeight = Inf;                         % Largest panorama height in pixels | Inf - no limit
                                                        % The smallest of the three sizes is used; the aspect ratio is kept.
                                                        % Planar, stereographic and vedutismo panoramas of a rotating camera never exceed 50 MP
input.panorama.canvasColor = 'black';                   % Panorama canvas color 'black' | 'white'
input.panorama.planarView = 'center';                   % Planar projection view direction:
                                                        % 'center'    - middle of the panorama (least stretch at the edges)
                                                        % 'minCanvas' - input image that gives the smallest canvas
                                                        % 'reference' - reference image from the bundle adjustment
input.panorama.planarFullHeight = true;                 % Planar projection height: true - full panorama (keeps the flared corners)
                                                        % false - crop to about 1.2x the scene height (PTGui-like framing)
input.panorama.planarWideAction = 'cylindrical';        % Planar projection of a panorama of 180 deg or more (does not fit on a plane)
                                                        % 'cylindrical' - warn and render cylindrical | 'warn' - warn and render planar anyway

%% Gain compensation
%--------------------------------------------------------------------------
input.gains.enabled = true;                             % One gain per image and color channel: true | false
input.gains.sigmaN = 10;                                % Standard deviations of the normalized intensity error
input.gains.sigmaG = 0.1;                               % Standard deviations of the gain
input.gains.perBlock = true;                            % seamFinder = 'graphcut' only: gain per image block, reduces vignetting. true | false

%% Blending
%--------------------------------------------------------------------------
input.blending.method = 'multiband';                    % 'multiband' | 'linear' | 'none'
input.blending.seamFinder = 'graphcut';                 % Multiband only: how overlapping images are combined
                                                        % 'graphcut' - one image per pixel, seams where images agree (no ghosting)
                                                        % 'none'     - weighted average of all images (uses bands and sigma)
input.blending.seamBands = 7;                           % 'graphcut' only: bands (5 - 7); more bands hide brightness steps better
input.blending.seamBase = 'seam';                       % 'graphcut' only: overall brightness (coarsest band) across the seams
                                                        % 'seam'    - blend near the seams only
                                                        % 'feather' - blend over the whole overlap (strong vignetting, little parallax)
input.blending.bands = 3;                               % bands (2 - 6 is enough); seamFinder = 'none' only
input.blending.sigma = 1;                               % Multi-band Gaussian sigma; seamFinder = 'none' only

%% Output
%--------------------------------------------------------------------------
input.output.save = true;                               % Write panorama image to disk: true | false
input.output.show = false;                              % Display panoramas in figure: true | false
input.output.format = 'jpg';                            % Format of the saved panoramas: 'jpg' (fast, small) | 'png' (lossless, slow)
                                                        % | 'tif' (lossless, fast, large)
input.output.jpegQuality = 95;                          % 'jpg' only: quality 0 - 100
input.output.imageNumbers = true;                       % Draw the image numbers on the annotated panorama: true | false (slow on very large panoramas)
input.output.imageOutlines = true;                      % Draw the image outlines on the annotated panorama, and the crop box in the figure: true | false
input.output.crop = false;                              % Crop panorama image: true | false
input.output.blackRange = 0;                            % Largest dark pixel value of the canvas when cropping (black canvas)
input.output.whiteRange = 250;                          % Smallest bright pixel value of the canvas when cropping (white canvas)

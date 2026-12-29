%% Inputs
%--------------------------------------------------------------------------
% All settings are properties of the object settings, grouped by stage:
%   Files, Parallel, Images, Features, Matching, Verification, Adjustment,
%   Straightening, Panorama, Gains, Blending, Output
%
% main.m runs this script. A wrong value gives an error with the allowed values.

settings = autopanostitch.Settings();

%% Files
%--------------------------------------------------------------------------
dataFolder = fullfile(fileparts(mfilename('fullpath')), '..', '..', '..', '..', '..', '..', '..', 'Team Work', 'Team CrackSTITCH');

settings.Files.ImageFolder = fullfile(dataFolder, 'Datasets', 'Generic'); % Folder that holds one subfolder of images per panorama set
settings.Files.Subfolder = '';                          % Folder inside ImageFolder that holds the image sets | '' - ImageFolder itself
settings.Files.SetList = '';                            % Text file with one folder per line, inside ImageFolder or complete | '' - all folders
settings.Files.SaveFolder = fullfile(dataFolder, 'Results', 'AutoPanoStitch', ...
    'MATLAB OO Program', 'Spherical 1 - MyTforms Maxmatches 500 MaxIter 100 Fglobal'); % Use a new folder for each run; files of the same name are replaced
settings.Files.WriteLog = true;                         % Write command window output to log.txt: true | false
settings.Files.LogFolder = fileparts(mfilename('fullpath')); % Folder for log.txt: the folder of main.m | '' - SaveFolder

%% Parallel computing
%--------------------------------------------------------------------------
settings.Parallel.NumWorkers = str2double(getenv('NUMBER_OF_PROCESSORS')); % Number of parallel workers; limited to the size of the 'Processes' profile
settings.Parallel.PoolType = 'processes';               % 'processes' | 'threads' (MATLAB's SIFT does not run on threads)
settings.Parallel.ImageSets = 'auto';                   % Image sets stitched at the same time: 1 - one after another
                                                        % 'auto' - two per GPU if the RAM allows | N - up to N sets
settings.Parallel.LargeSet = 10;                        % Sets with more images are always stitched alone, with all workers
settings.Parallel.MaxGPUs = Inf;                        % Largest number of GPUs that work together | Inf - all | 1 - one GPU
                                                        % Only large jobs (matching, panoramas) use several GPUs; the result is the same

%% Images
%--------------------------------------------------------------------------
settings.Images.AutoOrientation = true;                 % Detect and fix image orientation based on EXIF data: true | false
settings.Images.MaxHeight = 800;                        % Largest image height for the alignment in pixels | Inf - no limit (full size images)
settings.Images.MaxWidth = 800;                         % Largest image width for the alignment in pixels | Inf - no limit (full size images)
                                                        % Larger images are reduced to fit both; both Inf - original size

%% Feature extraction
%--------------------------------------------------------------------------
% SIFT recommended as you get large number of consistent features
settings.Features.Detector = 'SIFT';                    % 'SIFT' | 'vl_SIFT' | 'HARRIS' | 'FAST' | 'SURF' | 'BRISK' | 'ORB' | 'KAZE'
                                                        % Non-binary: 'SIFT' | 'vl_SIFT' | 'SURF' | 'KAZE'
                                                        % Binary: 'HARRIS' | 'FAST' | 'BRISK' | 'ORB'
settings.Features.Sigma = 1.6;                          % Sigma of the Gaussian (1.4142135623) -- SIFT only
settings.Features.LayersInOctave = 4;                   % Number of layers in each octave -- SIFT only
settings.Features.ContrastThreshold = 0.00133;          % Contrast threshold for selecting the strongest features,
                                                        % specified as a non-negative scalar in the range [0,1].
                                                        % The threshold is used to filter out weak features in
                                                        % low-contrast regions of the image. -- SIFT only
settings.Features.EdgeThreshold = 6;                    % Edge threshold, specified as a non-negative scalar greater than or equal to 1.
                                                        % The threshold is used to filter out unstable edge-like features  -- SIFT only

%% Feature matching
%--------------------------------------------------------------------------
settings.Matching.Pairwise = false;                     % true - match features by pairwise images | false - globally (needs opencv_world4120.dll)
settings.Matching.MaxRatio = 0.6;                       % Ratio test, in the range (0,1]
% Pairwise matching only
settings.Matching.UseMATLAB = true;                     % true - MATLAB's matchFeatures (very fast) | false - own code
settings.Matching.UseGPU = true;                        % true - compare all features on the GPUs (exact, repeatable)
                                                        % false, no GPU or binary features - method below on the CPU
settings.Matching.Method = 'Approximate';               % 'Exhaustive' | 'Approximate'
settings.Matching.NearestNeighbor = 'subsetpdist2';     % Nearest neighbor search of the own code: 'pca2nn' | 'subsetpdist2' | 'kdtree'
                                                        % Speed: fast | slow | fast (super slow without its MEX function, which is compiled for 64-bit Windows)
                                                        % Accuracy: ordinary | very accurate | accurate (best-bin-first search of Lowe, misses 1-3% of the matches)
settings.Matching.Threshold = 1.5;                      % Largest distance of a match in percent, in the range (0, 100]
                                                        % Depends on binary and non-binary features.
                                                        % Increase this to >= 10 for binary features
% Global matching only
settings.Matching.K = 10;                               % Neighbors per feature. Brown-Lowe uses k=4 (use many for some similar looking grayscale images)
settings.Matching.BruteForce = false;                   % Brute-force matcher for the binary features: true | false

%% Image matching (verification of the image pairs)
%--------------------------------------------------------------------------
settings.Verification.UseMATLAB = false;                % true - MATLAB's estgeotform2d | false - method below
settings.Verification.Method = 'ransac';                % 'ransac' | 'mlesac'. Both give consistent matches.
settings.Verification.MaxCandidates = 6;                % Potential image matches per image (Brown-Lowe use m = 6)
settings.Verification.MaxTrials = 1000;                 % RANSAC/MLESAC maximum iterations
settings.Verification.MaxDistance = 3.5;                % Maximum distance (pixels) increase this to get more matches.
                                                        % For large image RANSAC/MLESAC requires MaxDistance 1-3+ pixels
                                                        % more than the default value of 3.5 pixels.
settings.Verification.Confidence = 99.9;                % Inlier confidence [0, 100]
settings.Verification.Seed = 0;                         % Start of the random numbers; the same matches always give the same links
settings.Verification.ShowGraph = false;                % Display image matching graph
settings.Verification.ShowMatches = false;              % Display the matches of all linked image pairs, one after another

%% Bundle adjustment
%--------------------------------------------------------------------------
settings.Adjustment.MaxIterations = 100;                % Maximum Levenberg-Marquardt iterations
settings.Adjustment.Lambda = 1e-3;                      % Initial damping factor for LM
settings.Adjustment.HuberSigma = 2.0;                   % Huber loss function standard deviation
settings.Adjustment.MaxMatches = 500;                   % Maximum matches to consider per image pair
                                                        % 300 to 500 (500 sweet spot) | Inf for all
settings.Adjustment.OneDirection = false;               % false - two-directional residuals | true - one-directional residuals
settings.Adjustment.FocalMethod = 'shumSzeliskiOneHPaper'; % 'wConstraint' (higher sometimes)
                                                        % 'shumSzeliskiOneHPaper' (stable)
settings.Adjustment.Verbose = false;                    % true - display LM iterations | false - silent
settings.Adjustment.VerboseInit = false;                % true - display initialize R, K and f module outputs | false - silent

%% Panorama straightening
%--------------------------------------------------------------------------
settings.Straightening.Enabled = true;                  % true = auto mode | false = off
settings.Straightening.UpAngles = [60, 60, 105];        % Up angle thresholds
settings.Straightening.MaxRotation = 90;                % Rotation angle threshold

%% Panorama: camera motion, projection and size
%--------------------------------------------------------------------------
settings.Panorama.CameraMotion = 'auto';                % How the camera moved between the images:
                                                        % 'auto'              - rotating, or the best of the four flat motions if a flat scan is detected
                                                        % 'rotating'          - camera turns on the spot (3 angles and focal length)
                                                        %                       (perspective: use with Projection = "planar")
                                                        % 'planar'            - also Similarity. Flat scene: shift, rotation and scale (collage)
                                                        % 'planarSkew'        - also Affine. As 'planar', with skew and unequal scale
                                                        % 'planarPerspective' - also Projective, Homography. As 'planarSkew', with perspective (camera tilts)
                                                        % 'translation'       - also Shift only. Flat scene: images are moved, not changed (reposition)
                                                        % The four flat motions ignore the projection and straightening
settings.Panorama.Projection = "auto";                  % How the panorama of a rotating camera is drawn:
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
settings.Panorama.FullSize = false;                     % Images used for the panorama: true - original images, full size
                                                        % false - reduced images, small and fast
settings.Panorama.Scale = 100;                          % Panorama size in percent of the full size (1 - 100)
settings.Panorama.MaxWidth = Inf;                       % Largest panorama width in pixels | Inf - no limit
settings.Panorama.MaxHeight = Inf;                      % Largest panorama height in pixels | Inf - no limit
                                                        % The smallest of the three sizes is used; the aspect ratio is kept.
                                                        % Planar, stereographic and vedutismo panoramas of a rotating camera never exceed 50 MP
settings.Panorama.CanvasColor = 'black';                % Panorama canvas color 'black' | 'white'
settings.Panorama.PlanarView = 'center';                % Planar projection view direction:
                                                        % 'center'    - middle of the panorama (least stretch at the edges)
                                                        % 'minCanvas' - input image that gives the smallest canvas
                                                        % 'reference' - reference image from the bundle adjustment
settings.Panorama.PlanarFullHeight = true;              % Planar projection height: true - full panorama (keeps the flared corners)
                                                        % false - crop to about 1.2x the scene height (PTGui-like framing)
settings.Panorama.PlanarWideAction = 'cylindrical';     % Planar projection of a panorama of 180 deg or more (does not fit on a plane)
                                                        % 'cylindrical' - warn and render cylindrical | 'warn' - warn and render planar anyway

%% Gain compensation
%--------------------------------------------------------------------------
settings.Gains.Enabled = true;                          % One gain per image and color channel: true | false
settings.Gains.SigmaN = 10;                             % Standard deviations of the normalized intensity error
settings.Gains.SigmaG = 0.1;                            % Standard deviations of the gain
settings.Gains.PerBlock = true;                         % SeamFinder = 'graphcut' only: gain per image block, reduces vignetting. true | false

%% Blending
%--------------------------------------------------------------------------
settings.Blending.Method = 'multiband';                 % 'multiband' | 'linear' | 'none'
settings.Blending.SeamFinder = 'graphcut';              % Multiband only: how overlapping images are combined
                                                        % 'graphcut' - one image per pixel, seams where images agree (no ghosting)
                                                        % 'none'     - weighted average of all images (uses bands and sigma)
settings.Blending.SeamBands = 7;                        % 'graphcut' only: bands (5 - 7); more bands hide brightness steps better
settings.Blending.SeamBase = 'seam';                    % 'graphcut' only: overall brightness (coarsest band) across the seams
                                                        % 'seam'    - blend near the seams only
                                                        % 'feather' - blend over the whole overlap (strong vignetting, little parallax)
settings.Blending.Bands = 3;                            % bands (2 - 6 is enough); SeamFinder = 'none' only
settings.Blending.Sigma = 1;                            % Multi-band Gaussian sigma; SeamFinder = 'none' only

%% Output
%--------------------------------------------------------------------------
settings.Output.Save = true;                            % Write panorama image to disk: true | false
settings.Output.Show = false;                           % Display panoramas in figure: true | false
settings.Output.Format = 'jpg';                         % Format of the saved panoramas: 'jpg' (fast, small) | 'png' (lossless, slow)
                                                        % | 'tif' (lossless, fast, large)
settings.Output.JpegQuality = 95;                       % 'jpg' only: quality 0 - 100
settings.Output.ImageNumbers = true;                    % Draw the image numbers on the annotated panorama: true | false (slow on very large panoramas)
settings.Output.ImageOutlines = true;                   % Draw the image outlines on the annotated panorama, and the crop box in the figure: true | false
settings.Output.Crop = false;                           % Crop panorama image: true | false
settings.Output.BlackRange = 0;                         % Largest dark pixel value of the canvas when cropping (black canvas)
settings.Output.WhiteRange = 250;                       % Smallest bright pixel value of the canvas when cropping (white canvas)

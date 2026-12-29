classdef Settings
    %SETTINGS All settings of AutoPanoStitch, one object per group.
    %
    % Syntax
    %   settings = autopanostitch.Settings()
    %
    % Description
    %   A new object has the default values. A wrong value gives an error that names
    %   the setting and the allowed values.
    %
    % Example
    %   settings = autopanostitch.Settings();
    %   settings.Matching.MaxRatio = 0.7;
    %   settings.Panorama.Projection = ["planar", "cylindrical"];
    %
    % The settings of each group follow. "settings.Matching" shows the values of a group.
    %
    % Files: Folders of the images and results, and the log file.
    %   ImageFolder - Folder that holds one subfolder of images per image set
    %   Subfolder   - Folder inside ImageFolder that holds the image sets, "": ImageFolder itself
    %   SetList     - Text file with one folder per line, inside ImageFolder or complete, "": all folders
    %   SaveFolder  - Folder for the panoramas; must be set if Output.Save is true
    %   WriteLog    - Write the messages of a run to log.txt
    %   LogFolder   - Folder for log.txt, "": SaveFolder
    %
    % Parallel: Workers, GPUs and image sets at the same time.
    %   NumWorkers - Number of parallel workers; limited to the size of the "Processes" profile
    %   PoolType   - Kind of parallel pool (the SIFT of MATLAB does not run on threads) (processes | threads)
    %   ImageSets  - Image sets stitched at the same time: "auto" - two per GPU if the RAM allows | N - up to N sets
    %   LargeSet   - Sets with more images are stitched alone, with all workers
    %   MaxGPUs    - Largest number of GPUs that work together, Inf: all. The result is the same
    %
    % Images: Orientation and size of the images for the alignment.
    %   AutoOrientation - Turn the images upright with their EXIF data
    %   MaxHeight       - Largest image height for the alignment in pixels, Inf: no limit
    %   MaxWidth        - Largest image width for the alignment in pixels, Inf: no limit
    %
    % Features: Feature detector and the settings of SIFT.
    %   Detector          - Not binary: SIFT, vl_SIFT, SURF, KAZE | binary: HARRIS, FAST, BRISK, ORB (SIFT | vl_SIFT | HARRIS | FAST | SURF | BRISK | ORB | KAZE)
    %   Sigma             - SIFT only: sigma of the Gaussian
    %   LayersInOctave    - SIFT only: number of layers in each octave
    %   ContrastThreshold - SIFT only: removes weak features in regions of low contrast
    %   EdgeThreshold     - SIFT only: removes unstable features on edges
    %
    % Matching: Search for matching features.
    %   Pairwise        - true: match pairs of images | false: globally, needs opencv_world4120.dll
    %   MaxRatio        - Ratio test, in the range (0, 1]
    %   UseMATLAB       - Pairwise only: true - matchFeatures of MATLAB | false - own code
    %   UseGPU          - Pairwise only: compare all features on the GPUs (exact); without a GPU, Method on the CPU
    %   Method          - Pairwise only: search on the CPU (Exhaustive | Approximate)
    %   NearestNeighbor - Own code only: approximate search (pca2nn | subsetpdist2 | kdtree)
    %   Threshold       - Pairwise only: largest distance of a match in percent; 10 or more for binary features
    %   K               - Global only: neighbors per feature
    %   BruteForce      - Global only: compare all binary features
    %
    % Verification: Check of the image pairs with a homography.
    %   UseMATLAB     - true: estgeotform2d of MATLAB | false: Method
    %   Method        - Own code: robust estimation (ransac | mlesac)
    %   MaxCandidates - Candidate pairs per image
    %   MaxTrials     - Largest number of trials
    %   MaxDistance   - Largest distance of an inlier in pixels
    %   Confidence    - Confidence to find the best model in percent
    %   Seed          - Seed of the random numbers; every image pair has its own stream
    %   ShowGraph     - Show the graph of the linked images
    %   ShowMatches   - Show the matches of all linked pairs, one after another
    %
    % Adjustment: Bundle adjustment.
    %   MaxIterations - Largest number of Levenberg-Marquardt iterations
    %   Lambda        - First damping factor
    %   HuberSigma    - Limit of the Huber cost in pixels
    %   MaxMatches    - Largest number of matches per image pair, Inf: all
    %   OneDirection  - false: errors in both images | true: in one image
    %   FocalMethod   - Start value of the focal length (shumSzeliskiOneHPaper | wConstraint)
    %   Verbose       - Report every step of the adjustment
    %   VerboseInit   - Report the start values of the cameras
    %
    % Straightening: Upright panoramas.
    %   Enabled     - Straighten the panoramas of rotating cameras
    %   UpAngles    - Limits of the angle between "up" and the world axis in degrees
    %   MaxRotation - Largest rotation in degrees
    %
    % Panorama: Camera motion, projection and size of the panorama.
    %   CameraMotion     - How the camera moved; "auto" detects flat scans and chooses their motion (auto | rotating | planar | planarSkew | planarPerspective | translation)
    %   Projection       - Names of autopanostitch.projections.Projection.names, "auto" or "all"; several as a string array
    %   FullSize         - true: render the original images | false: the reduced ones
    %   Scale            - Panorama size in percent of the full size
    %   MaxWidth         - Largest panorama width in pixels
    %   MaxHeight        - Largest panorama height in pixels
    %   CanvasColor      - Color of the empty canvas (black | white)
    %   PlanarView       - View of the planar projection: middle | image with the smallest canvas | reference image (center | minCanvas | reference)
    %   PlanarFullHeight - Planar projection: false crops it to about 1.2 times the scene height
    %   PlanarWideAction - Planar projection of 180 degrees or more: draw it cylindrical | only warn (cylindrical | warn)
    %
    % Gains: Gain compensation.
    %   Enabled  - One gain per image and color channel
    %   SigmaN   - Standard deviation of the intensity error
    %   SigmaG   - Standard deviation of the gain
    %   PerBlock - With graph-cut seams: one gain per image block as well
    %
    % Blending: Seams and blending.
    %   Method     - How the images are blended (multiband | linear | none)
    %   SeamFinder - Multiband only: one image per pixel | weighted average (graphcut | none)
    %   SeamBands  - Graph cut only: number of bands
    %   SeamBase   - Graph cut only: coarsest band near the seams | over the whole overlap (seam | feather)
    %   Bands      - Without seams only: number of bands
    %   Sigma      - Without seams only: sigma of the Gaussian
    %
    % Output: Saved and shown pictures.
    %   Save          - Save the panoramas
    %   Show          - Show the panoramas in figures
    %   Format        - File format (jpg | png | tif)
    %   JpegQuality   - Quality of JPEG files
    %   ImageNumbers  - Draw the image numbers on the annotated copy
    %   ImageOutlines - Draw the image outlines on the annotated copy
    %   Crop          - Save a cropped copy as well
    %   BlackRange    - Cropping: largest value of a black canvas
    %   WhiteRange    - Cropping: smallest value of a white canvas
    %
    % See also: autopanostitch.Stitcher

    properties
        % Folders of the images and results, and the log file.
        Files (1, 1) autopanostitch.settings.Files = autopanostitch.settings.Files()
        % Workers, GPUs and image sets at the same time.
        Parallel (1, 1) autopanostitch.settings.Parallel = autopanostitch.settings.Parallel()
        % Orientation and size of the images for the alignment.
        Images (1, 1) autopanostitch.settings.Images = autopanostitch.settings.Images()
        % Feature detector and the settings of SIFT.
        Features (1, 1) autopanostitch.settings.Features = autopanostitch.settings.Features()
        % Search for matching features.
        Matching (1, 1) autopanostitch.settings.Matching = autopanostitch.settings.Matching()
        % Check of the image pairs with a homography.
        Verification (1, 1) autopanostitch.settings.Verification = autopanostitch.settings.Verification()
        % Bundle adjustment.
        Adjustment (1, 1) autopanostitch.settings.Adjustment = autopanostitch.settings.Adjustment()
        % Upright panoramas.
        Straightening (1, 1) autopanostitch.settings.Straightening = autopanostitch.settings.Straightening()
        % Camera motion, projection and size of the panorama.
        Panorama (1, 1) autopanostitch.settings.Panorama = autopanostitch.settings.Panorama()
        % Gain compensation.
        Gains (1, 1) autopanostitch.settings.Gains = autopanostitch.settings.Gains()
        % Seams and blending.
        Blending (1, 1) autopanostitch.settings.Blending = autopanostitch.settings.Blending()
        % Saved and shown pictures.
        Output (1, 1) autopanostitch.settings.Output = autopanostitch.settings.Output()
    end
end

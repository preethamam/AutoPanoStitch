function [descriptors, validPts] = getFeaturePoints(options, image)
    %GETFEATUREPOINTS Detect keypoints and extract features for an image.
    %
    % Syntax
    %   [descriptors, validPts] = getFeaturePoints(options, image)
    %
    % Description
    %   Converts the input image to grayscale if needed and detects features
    %   according to options.detector. Supports MATLAB detectors and 'vl_SIFT'
    %   (needs the VLFeat toolbox).
    %   Returns the descriptors and an N-by-2 array of keypoint locations.
    %
    % Inputs
    %   options     - Struct input.features with the field detector: 'HARRIS' | 'SIFT' | 'vl_SIFT' |
    %                   'FAST' | 'SURF' | 'BRISK' | 'ORB' | 'KAZE'. 'SIFT' also needs
    %                   layersInOctave, contrastThreshold, edgeThreshold and sigma.
    %   image       - Numeric image, grayscale or RGB.
    %
    % Outputs
    %   descriptors - N-by-D descriptor matrix, or a binaryFeatures object for detectors
    %              with binary descriptors (e.g., ORB and BRISK).
    %   validPts    - N-by-2 array of [x y] keypoint coordinates (double).

    arguments
        options (1, 1) struct
        image {mustBeNumeric}
    end

    if size(image, 3) > 1
        grayImage = rgb2gray(image);
    else
        grayImage = image;
    end

    switch options.detector
        case 'HARRIS'
            points = detectHarrisFeatures(grayImage);

        case 'SIFT'
            points = detectSIFTFeatures(grayImage, 'NumLayersInOctave', options.layersInOctave, ...
                ContrastThreshold = options.contrastThreshold, ...
                EdgeThreshold = options.edgeThreshold, ...
                Sigma = options.sigma);
        case 'vl_SIFT'
            [locations, descriptors] = vl_sift(single(grayImage), 'Octaves', 8);
            descriptors = descriptors';

            if ~isempty(locations)
                validPts = locations(1:2, :)';
            else
                validPts = [];
            end

        case 'FAST'
            points = detectFASTFeatures(grayImage);

        case 'SURF'
            points = detectSURFFeatures(grayImage, 'NumOctaves', 8);

        case 'BRISK'
            points = detectBRISKFeatures(grayImage);

        case 'ORB'
            points = detectORBFeatures(grayImage);

        case 'KAZE'
            points = detectKAZEFeatures(grayImage);

        otherwise
            error('Need a valid input!')
    end

    % Get features and valid points for other than vl_SIFT
    if ~(strcmp(options.detector, 'vl_SIFT'))
        [descriptors, validPts] = extractFeatures(grayImage, points);
        validPts = double(validPts.Location);
    end

end

function file = loadOpenCV()
    %LOADOPENCV Let Windows find the OpenCV library that flann_knn_win needs.
    %
    % Syntax
    %   loadOpenCV()
    %   file = loadOpenCV()
    %
    % Description
    %   opencv_world4120.dll is stored once, in the root folder of the project, for all
    %   versions of AutoPanoStitch. This function adds that folder to the search path of
    %   the MATLAB process. A copy next to flann_knn_win is used first.
    %
    % Outputs
    %   file - Full name of the DLL, '' if there is none. Always '' on macOS and Linux,
    %          where OpenCV is a part of flann_knn_win.
    %
    % See also: featureMatchingGlobal

    file = '';
    if ~ispc, return, end % OpenCV is a part of the MEX function
    program = fileparts(fileparts(mfilename('fullpath')));

    for folder = {fullfile(program, 'mex'), fileparts(fileparts(program))}
        candidate = fullfile(folder{1}, 'opencv_world4120.dll');
        if ~isfile(candidate), continue, end
        file = candidate;

        if ~contains([getenv('PATH'), pathsep], [folder{1}, pathsep], 'IgnoreCase', true)
            setenv('PATH', [folder{1}, pathsep, getenv('PATH')]);
        end

        return
    end

end

classdef OpenCvLibrary
    %OPENCVLIBRARY Finds the OpenCV library that global matching needs.
    %
    % Description
    %   The installed toolbox has the DLL next to the MEX functions. In the
    %   repository there is a single copy in the root folder, for all versions. On
    %   macOS and Linux, OpenCV is a part of the MEX function.

    properties (Constant)
        FileName = 'opencv_world4120.dll'
    end

    methods (Static)
        function load()
            %LOAD Check the MEX function, and let Windows find the DLL when it starts.
            %
            % Syntax
            %   OpenCvLibrary.load()

            if exist('flannKnnMex', 'file') ~= 3
                error('autopanostitch:OpenCvLibrary:Mex', ['Global matching needs flannKnnMex, which is not compiled ', ...
                    'for this system. Compile it as described in docs/matlab.md, or use Matching.Pairwise = true.']);
            end

            if ~ispc, return, end % OpenCV is a part of the MEX function
            folder = fileparts(autopanostitch.matching.OpenCvLibrary.find());

            if ~contains([getenv('PATH'), pathsep], [folder, pathsep], 'IgnoreCase', true)
                setenv('PATH', [folder, pathsep, getenv('PATH')]);
            end
        end

        function file = find()
            %FIND Full name of the DLL.
            %
            % Syntax
            %   file = OpenCvLibrary.find()
            %
            % Outputs
            %   file - File name. It is an error if there is no DLL, or only the
            %          placeholder that Git LFS leaves without a download.

            name = autopanostitch.matching.OpenCvLibrary.FileName;
            folder = fileparts(which('flannKnnMex'));
            if isempty(folder), error('autopanostitch:OpenCvLibrary:Mex', 'flannKnnMex is not on the path.'); end

            for level = 0:4 % toolbox/derived, then up to the root folder of the repository
                file = fullfile(folder, name);

                if isfile(file)

                    if dir(file).bytes < 1e6
                        error('autopanostitch:OpenCvLibrary:Placeholder', ...
                            '%s is only a Git LFS placeholder. Run "git lfs pull" to download the library.', file);
                    end

                    return
                end

                folder = fileparts(folder);
            end

            error('autopanostitch:OpenCvLibrary:Missing', ...
                'Global matching needs %s. Use Matching.Pairwise = true to do without it.', name);
        end
    end
end

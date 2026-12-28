function results = runAllTests()
    %RUNALLTESTS Run all tests of AutoPanoStitch.
    %
    % Syntax
    %   results = runAllTests()
    %
    % Description
    %   The tests use synthetic data and write only to a temporary folder. They take
    %   one to two minutes. Tests of the GPU are skipped on computers without one.
    %
    % Outputs
    %   results - Array of matlab.unittest.TestResult.
    %
    % See also: runtests

    addpath(genpath(fileparts(fileparts(mfilename('fullpath')))));
    results = runtests(fileparts(mfilename('fullpath')));
    disp(table(results));
end

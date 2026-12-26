function input = defaultInput()
    %DEFAULTINPUT Settings of inputs.m that write nothing.
    %
    % Syntax
    %   input = defaultInput()
    %
    % Outputs
    %   input - Settings struct without saving, figures and log file.

    inputs; % script that fills the struct input
    input.output.save = false;
    input.output.show = false;
    input.files.writeLog = false;
end

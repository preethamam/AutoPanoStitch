classdef MessageLog < handle
    %MESSAGELOG Messages of the processing steps.
    %
    % Syntax
    %   log = autopanostitch.utils.MessageLog()
    %   log = autopanostitch.utils.MessageLog(echo)
    %
    % Description
    %   The calculations never print. They add their messages to a log, and Stitcher
    %   decides what happens with them: with echo = true, they appear at once.
    %
    % Inputs
    %   echo - true: print every message as soon as it is added (default false).

    properties (SetAccess = immutable)
        Echo (1, 1) logical
    end

    properties (SetAccess = private)
        % All messages as one text; not collected if they are printed
        Text (1, :) char = ''
    end

    methods
        function obj = MessageLog(echo)
            arguments
                echo (1, 1) logical = false
            end

            obj.Echo = echo;
        end

        function add(obj, format, varargin)
            %ADD Add a message.
            %
            % Syntax
            %   obj.add(format)
            %   obj.add(format, value1, value2, ...)
            %
            % Inputs
            %   format   - Text with the placeholders of sprintf.
            %   varargin - Values for the placeholders.

            arguments
                obj (1, 1)
                format {mustBeTextScalar}
            end

            arguments (Repeating)
                varargin
            end

            text = sprintf(format, varargin{:});
            if obj.Echo, fprintf('%s', text); else, obj.Text = [obj.Text, text]; end
        end
    end
end

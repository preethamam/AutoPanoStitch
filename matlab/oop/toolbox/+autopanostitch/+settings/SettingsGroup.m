classdef (Abstract) SettingsGroup
    %SETTINGSGROUP Base class of the settings groups.
    %
    % Description
    %   Holds the checks that several groups share.
    %
    % See also: autopanostitch.Settings

    methods (Static)
        function mustBeCountOrAuto(value)
            %MUSTBECOUNTORAUTO Check for a positive whole number or "auto".
            %
            % Syntax
            %   SettingsGroup.mustBeCountOrAuto(value)
            %
            % Inputs
            %   value - Value to check.

            arguments
                value
            end

            isAuto = (ischar(value) || isstring(value)) && isscalar(string(value)) && strcmpi(value, "auto");
            isCount = isnumeric(value) && isscalar(value) && value >= 1 && value == round(value);

            if ~isAuto && ~isCount
                error('autopanostitch:settings:Count', 'The value must be "auto" or a positive whole number.');
            end
        end

        function count = numProcessors()
            %NUMPROCESSORS Number of logical processors of this computer.
            %
            % Syntax
            %   count = SettingsGroup.numProcessors()
            %
            % Outputs
            %   count - Number of processors, at least 1.

            count = str2double(getenv('NUMBER_OF_PROCESSORS')); % Windows only
            if isnan(count), count = maxNumCompThreads; end
        end
    end

    methods (Static, Access = protected)
        function value = choice(value, allowed, name)
            %CHOICE Check a text setting, regardless of upper and lower case.
            %
            % Syntax
            %   value = obj.choice(value, allowed, name)
            %
            % Inputs
            %   value   - Text to check.
            %   allowed - String array of the allowed values.
            %   name    - Name of the setting for the error message.
            %
            % Outputs
            %   value - The allowed value that was meant.

            arguments
                value {mustBeTextScalar}
                allowed (1, :) string
                name (1, 1) string
            end

            match = allowed(strcmpi(allowed, value));

            if isempty(match)
                error('autopanostitch:settings:Choice', 'The setting %s cannot be "%s". Allowed values: %s.', ...
                    name, value, strjoin("""" + allowed + """", ', '));
            end

            value = match(1);
        end
    end
end

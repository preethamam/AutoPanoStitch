classdef SettingsTest < SyntheticTestCase
    %SETTINGSTEST Tests of the settings.

    properties (TestParameter)
        % Group, setting, wrong value
        wrong = struct( ...
            'text', {{'Matching', 'Method', "fast"}}, ...
            'detector', {{'Features', 'Detector', "sfit"}}, ...
            'projection', {{'Panorama', 'Projection', "flat"}}, ...
            'motion', {{'Panorama', 'CameraMotion', "walking"}}, ...
            'blending', {{'Blending', 'Method', "blur"}}, ...
            'format', {{'Output', 'Format', "gif"}}, ...
            'ratio', {{'Matching', 'MaxRatio', 2}}, ...
            'height', {{'Images', 'MaxHeight', -1}}, ...
            'sets', {{'Parallel', 'ImageSets', 1.5}})
        choice = struct('method', {{'Matching', 'Method', "Exhaustive"}}, ...
            'format', {{'Output', 'Format', "png"}}, 'motion', {{'Panorama', 'CameraMotion', "rotating"}})
    end

    methods (Test)
        function testWrongValue(testCase, wrong)
            % A wrong value gives an error that names the setting
            settings = autopanostitch.Settings();
            message = '';

            try
                settings.(wrong{1}).(wrong{2}) = wrong{3};
            catch ME
                message = ME.message;
            end

            testCase.verifySubstring(message, wrong{2});
        end

        function testAllowedValues(testCase, choice)
            % The error lists the allowed values, and the case of the text doesn't matter
            settings = autopanostitch.Settings();
            settings.(choice{1}).(choice{2}) = upper(choice{3});
            testCase.verifyEqual(settings.(choice{1}).(choice{2}), choice{3});

            try
                settings.(choice{1}).(choice{2}) = "wrong";
            catch ME
                testCase.verifySubstring(ME.message, char(choice{3}));
            end
        end

        function testInputs(testCase)
            % inputs.m runs and lists every setting. The values may differ from the
            % defaults; "buildtool package" puts the defaults into the toolbox file
            file = fullfile(fileparts(fileparts(mfilename('fullpath'))), 'inputs.m');
            settings = [];
            run(file);
            testCase.verifyClass(settings, "autopanostitch.Settings");
            defaults = autopanostitch.Settings();
            text = fileread(file);

            for group = string(properties(defaults))'
                for name = string(properties(defaults.(group)))'
                    testCase.verifySubstring(text, char("settings." + group + "." + name + " = "));
                end
            end
        end

        function testHelp(testCase)
            % The help of Settings and of each group lists every setting with the comment
            % above its property
            folder = fileparts(which('autopanostitch.Settings'));
            settings = autopanostitch.Settings();
            allHelp = string(help('autopanostitch.Settings'));

            for group = string(properties(settings))'
                groupHelp = string(help("autopanostitch.settings." + group));
                code = fileread(fullfile(folder, '+settings', group + ".m"));
                section = extractAfter(allHelp, newline + "  " + group + ": ");
                testCase.assertFalse(ismissing(section), group);
                section = extractBefore(section + newline + " " + newline, newline + " " + newline);

                for name = string(properties(settings.(group)))'
                    comment = regexp(code, "% ([^\r\n]+)\r?\n +" + name + " [({]", 'tokens', 'once');
                    line = "\n +" + name + " +- " + regexptranslate('escape', comment{1}) + "(\s|$)";
                    testCase.verifyMatches(section, line);
                    testCase.verifyMatches(groupHelp, line);
                end
            end
        end

        function testUnknownSetting(testCase)
            % A typing mistake is noticed
            testCase.verifyError(@() setUnknown(testCase), 'MATLAB:noPublicFieldForClass');
        end

        function testMissingSaveFolder(testCase)
            % Saving without a folder stops before the work starts
            testCase.verifyError(@() autopanostitch.Stitcher(), 'autopanostitch:PanoramaWriter:Folder');
        end
    end

    methods (Access = private)
        function setUnknown(~)
            % Assign a setting that does not exist
            settings = autopanostitch.Settings();
            settings.Matching.MaxRatoi = 0.5;
        end
    end
end

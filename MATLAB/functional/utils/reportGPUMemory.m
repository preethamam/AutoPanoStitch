function reportGPUMemory(label)
    %REPORTGPUMEMORY Print how much memory of the current GPU is in use.
    %
    % Syntax
    %   reportGPUMemory(label)
    %
    % Inputs
    %   label - Text at the start of the printed line.
    %
    % Notes
    %   - Does nothing without a GPU.
    %
    % See also: gpuDevice

    arguments
        label {mustBeTextScalar}
    end

    if gpuDeviceCount > 0
        g = gpuDevice;
        usedMB = (g.TotalMemory - g.AvailableMemory) / 1e6;
        totalMB = g.TotalMemory / 1e6;
        fprintf('[%s] GPU Memory: %.0f / %.0f MB (%.1f%% used)\n', ...
            label, usedMB, totalMB, 100 * usedMB / totalMB);
    end

end

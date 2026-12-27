classdef Gpu
    %GPU Helpers for optional graphics cards.
    %
    % Description
    %   Every step also runs without a GPU.

    methods (Static)
        function tf = isAvailable()
            %ISAVAILABLE True if MATLAB can use a GPU.
            %
            % Syntax
            %   tf = Gpu.isAvailable()
            %
            % Outputs
            %   tf - Logical scalar.

            tf = gpuDeviceCount > 0;
        end

        function result = tryOnGpu(task, useGPU)
            %TRYONGPU Run a task on the GPU, or on the CPU if the GPU memory is too small.
            %
            % Syntax
            %   result = Gpu.tryOnGpu(task, useGPU)
            %
            % Inputs
            %   task   - Function handle with the input useGPU.
            %   useGPU - false: CPU only.
            %
            % Outputs
            %   result - Output of the task.

            arguments
                task (1, 1) function_handle
                useGPU (1, 1) logical
            end

            try
                result = task(useGPU);
            catch ME
                if ~useGPU || ~autopanostitch.internal.Gpu.isMemoryError(ME), rethrow(ME); end
                result = task(false);
            end
        end

        function tf = isMemoryError(ME)
            %ISMEMORYERROR True if an error means that the GPU memory was too small.
            %
            % Syntax
            %   tf = obj.isMemoryError(ME)
            %
            % Inputs
            %   ME - MException object.
            %
            % Outputs
            %   tf - Logical scalar.

            arguments
                ME (1, 1) MException
            end

            tf = contains([ME.identifier ' ' ME.message], {'OOM', 'memory'}, 'IgnoreCase', true);
        end

        function text = memoryReport(label)
            %MEMORYREPORT Used and total memory of the current GPU as text.
            %
            % Syntax
            %   text = Gpu.memoryReport(label)
            %
            % Inputs
            %   label - Text at the start of the line.
            %
            % Outputs
            %   text - One line, or '' without a GPU.

            arguments
                label {mustBeTextScalar}
            end

            text = '';
            if gpuDeviceCount == 0, return, end
            g = gpuDevice;
            usedMB = (g.TotalMemory - g.AvailableMemory) / 1e6;
            totalMB = g.TotalMemory / 1e6;
            text = sprintf('[%s] GPU Memory: %.0f / %.0f MB (%.1f%% used)\n', ...
                label, usedMB, totalMB, 100 * usedMB / totalMB);
        end
    end
end

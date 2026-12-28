#include <cuda_runtime.h>

#include "cuda/cuda_devices.h"

namespace autopanostitch {
namespace {

/// Small kernel with a known result.
/// @param values Gets the square of each index.
/// @param count Number of values.
__global__ void write_squares(int* values, int count) {
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i < count) values[i] = i * i;
}

/// Runs a kernel and checks its result.
/// @return true: the GPU works.
bool can_compute() {
  constexpr int count = 1000;
  int* values = nullptr;
  if (cudaMalloc(&values, count * sizeof(int)) != cudaSuccess) return false;
  write_squares<<<4, 256>>>(values, count);
  std::vector<int> result(count);
  bool is_right = cudaMemcpy(result.data(), values, count * sizeof(int), cudaMemcpyDeviceToHost) == cudaSuccess;
  for (int i = 0; is_right && i < count; ++i) is_right = result[static_cast<std::size_t>(i)] == i * i;
  cudaFree(values);
  return is_right;
}

}  // namespace

std::vector<Device> CudaDevices::find() {
  std::vector<Device> found;
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess) return found;  // no driver or no GPU
  int previous = 0;
  cudaGetDevice(&previous);

  for (int index = 0; index < count; ++index) {
    cudaDeviceProp properties{};
    Device device;
    device.index = index;
    if (cudaGetDeviceProperties(&properties, index) != cudaSuccess || cudaSetDevice(index) != cudaSuccess ||
        cudaMemGetInfo(&device.free_memory, &device.total_memory) != cudaSuccess || !can_compute()) {
      cudaGetLastError();  // forget the error of this GPU
      continue;
    }
    device.name = properties.name;
    found.push_back(device);
  }
  if (count > 0) cudaSetDevice(previous);
  return found;
}

}  // namespace autopanostitch

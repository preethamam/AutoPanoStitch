#pragma once

#include <vector>

#include "autopanostitch/device_pool.h"

namespace autopanostitch {

/// Finds the GPUs with the CUDA runtime. Only the files in src/cuda include CUDA headers.
class CudaDevices {
 public:
  /// @return All GPUs that work: each one has to run a small kernel correctly.
  [[nodiscard]] static std::vector<Device> find();
};

}  // namespace autopanostitch

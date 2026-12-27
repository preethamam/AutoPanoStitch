#include "autopanostitch/device_pool.h"

#include <algorithm>
#include <cstddef>

#ifdef AUTOPANOSTITCH_HAS_CUDA
#include "cuda/cuda_devices.h"
#endif

namespace autopanostitch {

DevicePool::DevicePool(int max_devices) {
#ifdef AUTOPANOSTITCH_HAS_CUDA
  if (max_devices > 0) devices_ = CudaDevices::find();
#endif
  devices_.resize(std::min(devices_.size(), static_cast<std::size_t>(std::max(max_devices, 0))));
  for (std::size_t d = 0; d < devices_.size(); ++d) locks_.push_back(std::make_unique<std::mutex>());
  storage_.resize(devices_.size());
}

DevicePool::Lease DevicePool::lease() const {
  const std::size_t first = turn_++;
  for (std::size_t k = 0; k < devices_.size(); ++k) {
    const std::size_t device = (first + k) % devices_.size();
    if (std::unique_lock lock{*locks_[device], std::try_to_lock}) return {device, std::move(lock), storage_[device]};
  }
  return lease(first % devices_.size());
}

bool DevicePool::is_built_with_cuda() noexcept {
#ifdef AUTOPANOSTITCH_HAS_CUDA
  return true;
#else
  return false;
#endif
}

}  // namespace autopanostitch

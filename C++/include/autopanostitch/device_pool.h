#pragma once

#include <atomic>
#include <cstddef>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace autopanostitch {

/// A GPU of this computer.
struct Device {
  int index = 0;
  std::string name;
  std::size_t total_memory = 0;  ///< bytes
  std::size_t free_memory = 0;   ///< bytes
};

/// Finds the GPUs when the program runs. Without CUDA, a driver or a supported GPU the
/// pool is empty, and the CPU does all the work.
class DevicePool {
 public:
  /// Use at most `max_devices` GPUs.
  explicit DevicePool(int max_devices);

  [[nodiscard]] const std::vector<Device>& devices() const noexcept { return devices_; }
  [[nodiscard]] bool empty() const noexcept { return devices_.empty(); }

  /// Wait until nobody else uses a GPU, given by its position in devices(). Whoever holds the
  /// lock must not start TBB tasks: they could wait for the same GPU.
  [[nodiscard]] std::unique_lock<std::mutex> reserve(std::size_t device) const {
    return std::unique_lock{*locks_[device]};
  }

  /// A GPU for one user: its position in devices() and the lock.
  struct Lease {
    std::size_t device;
    std::unique_lock<std::mutex> lock;
    /// Memory that the users of this GPU keep for the next one.
    std::shared_ptr<void>& storage;
  };
  [[nodiscard]] Lease lease(std::size_t device) const { return {device, reserve(device), storage_[device]}; }
  /// A GPU that nobody uses, or the next one that becomes free in turn.
  [[nodiscard]] Lease lease() const;

  /// Whether the program was built with CUDA.
  [[nodiscard]] static bool is_built_with_cuda() noexcept;

 private:
  std::vector<Device> devices_;
  std::vector<std::unique_ptr<std::mutex>> locks_;
  mutable std::vector<std::shared_ptr<void>> storage_;
  mutable std::atomic<std::size_t> turn_{0};
};

}  // namespace autopanostitch

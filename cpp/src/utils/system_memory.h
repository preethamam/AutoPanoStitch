#pragma once

namespace autopanostitch {

/// Main memory of this computer.
class SystemMemory {
 public:
  /// @return Free memory in GB; 0 if the system does not tell it.
  [[nodiscard]] static double free_gigabytes();
};

}  // namespace autopanostitch

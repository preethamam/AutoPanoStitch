#pragma once

#include <chrono>

namespace autopanostitch {

/// Measures the time since its creation.
class Stopwatch {
 public:
  /// @return Seconds since the creation.
  [[nodiscard]] double seconds() const { return std::chrono::duration<double>(Clock::now() - start_).count(); }

 private:
  using Clock = std::chrono::steady_clock;
  Clock::time_point start_ = Clock::now();
};

}  // namespace autopanostitch

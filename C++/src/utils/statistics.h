#pragma once

#include <vector>

namespace autopanostitch {

/// Statistics as MATLAB defines them.
class Statistics {
 public:
  /// Middle value, or the mean of the two middle values; NaN without values.
  [[nodiscard]] static double median(std::vector<double> values);
};

}  // namespace autopanostitch

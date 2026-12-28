#pragma once

#include "matching/neighbors.h"

namespace autopanostitch {

/// Fast approximate search with FLANN, the library of OpenCV: KD-trees for numbers and
/// locality-sensitive hashing for binary descriptors.
class FlannSearch {
 public:
  /// The k nearest descriptors of every descriptor of the pool, including itself. The trees are
  /// built with random numbers; the same seed gives the same result.
  /// @param pool Descriptors of all images.
  /// @param k Neighbors per descriptor.
  /// @param seed Start value of the random numbers.
  /// @return The neighbors, sorted by distance.
  [[nodiscard]] static Neighbors search(const DescriptorPool& pool, int k, int seed);
};

}  // namespace autopanostitch

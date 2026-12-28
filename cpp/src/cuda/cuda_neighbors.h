#pragma once

#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "autopanostitch/device_pool.h"
#include "matching/neighbors.h"

namespace autopanostitch {

/// Finds nearest descriptors by comparing all of them on the GPUs. The result does not
/// depend on the number of GPUs.
class CudaNeighbors {
 public:
  /// Nearest features of two images in both directions.
  struct PairResult {
    ExactSearch::Pair found;          // for each feature of the first image
    std::vector<int> best_of_second;  // nearest feature of the first image
  };

  /// The k nearest descriptors of every descriptor of the pool, including itself. Nothing if
  /// the GPUs cannot do it, for example because the memory is too small.
  /// @param pool Descriptors of all images.
  /// @param k Neighbors per descriptor.
  /// @param devices The GPUs.
  /// @return The neighbors, sorted by distance.
  [[nodiscard]] static std::optional<Neighbors> search(const DescriptorPool& pool, int k, const DevicePool& devices);

  /// Nearest features of each pair of images, given by their indices.
  /// @param pool Descriptors of all images.
  /// @param pairs First and second image of each pair.
  /// @param devices The GPUs.
  /// @return One result per pair; nothing if the GPUs cannot do it.
  [[nodiscard]] static std::optional<std::vector<PairResult>> compare(const DescriptorPool& pool,
                                                                      std::span<const std::pair<int, int>> pairs,
                                                                      const DevicePool& devices);
};

}  // namespace autopanostitch

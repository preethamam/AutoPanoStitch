#pragma once

#include <vector>

#include "autopanostitch/device_pool.h"
#include "matching/pairwise_matcher.h"

namespace autopanostitch {

/// Compares the features of two images with the functions of OpenCV that matchFeatures of MATLAB
/// uses, too, and keeps the matches by its rules. With a GPU, the features made of numbers are
/// compared there, as in the MATLAB version; the result is that of the exhaustive search.
class OpenCvMatcher final : public PairwiseMatcher {
 public:
  /// Without `use_gpu` the search always runs on the CPU.
  /// @param settings Settings of the user; the needed values are copied.
  /// @param seed Seed of the random numbers.
  /// @param devices GPUs for the comparison.
  OpenCvMatcher(const MatchingSettings& settings, int seed, const DevicePool& devices);

  [[nodiscard]] std::vector<ImagePair> match(const std::vector<Image>& images) const override;

 private:
  [[nodiscard]] std::vector<Match> match_pair(const DescriptorPool& pool, int i, int j) const override;
  /// Largest distance of a match: the threshold in percent of the largest possible one.
  /// @param pool Descriptors of all images.
  /// @return Squared Euclidean distance, or Hamming distance.
  [[nodiscard]] float limit(const DescriptorPool& pool) const noexcept;

  bool use_gpu_;
  const DevicePool& devices_;
};

}  // namespace autopanostitch

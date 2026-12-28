#pragma once

#include "autopanostitch/feature_matcher.h"
#include "matching/neighbors.h"

namespace autopanostitch {

/// Searches the features of all images together, as in the paper: a match has to be clearly
/// closer than the next feature of another image.
class GlobalMatcher final : public FeatureMatcher {
 public:
  /// `devices` must exist as long as the matcher.
  /// @param settings Settings of the user; the needed values are copied.
  /// @param devices GPUs for the exact search.
  GlobalMatcher(const Settings& settings, const DevicePool& devices);

  [[nodiscard]] std::vector<ImagePair> match(const std::vector<Image>& images) const override;

  /// Neighbors from FLANN, or exact ones with matching.bruteForce, on the GPUs if possible.
  /// @param pool Descriptors of all images.
  /// @return The k nearest descriptors of each one.
  [[nodiscard]] Neighbors search(const DescriptorPool& pool) const;

  /// Ratio test. It lists a match twice if both features find each other.
  /// @param neighbors Result of search().
  /// @param pool Descriptors of all images.
  /// @param max_ratio Limit of the ratio of the distances.
  /// @return One entry per image pair, in the order of ImagePair::all.
  [[nodiscard]] static std::vector<ImagePair> filter(const Neighbors& neighbors, const DescriptorPool& pool,
                                                     double max_ratio);

 private:
  int k_;
  double max_ratio_;
  bool compare_all_;
  bool use_gpu_;
  int seed_;
  const DevicePool& devices_;
};

}  // namespace autopanostitch

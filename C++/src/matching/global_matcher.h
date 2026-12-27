#pragma once

#include "autopanostitch/feature_matcher.h"
#include "matching/neighbors.h"

namespace autopanostitch {

/// Searches the features of all images together, as in the paper: a match has to be clearly
/// closer than the next feature of another image.
class GlobalMatcher final : public FeatureMatcher {
 public:
  GlobalMatcher(const Settings& settings, const DevicePool& devices);

  [[nodiscard]] std::vector<ImagePair> match(const std::vector<Image>& images) const override;

  /// Neighbors from FLANN, or exact ones with matching.bruteForce, on the GPUs if possible.
  [[nodiscard]] Neighbors search(const DescriptorPool& pool) const;

  /// Ratio test. It lists a match twice if both features find each other.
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

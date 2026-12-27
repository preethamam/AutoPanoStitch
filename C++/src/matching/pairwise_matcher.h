#pragma once

#include <cstddef>
#include <span>
#include <vector>

#include "autopanostitch/feature_matcher.h"
#include "matching/neighbors.h"

namespace autopanostitch {

/// Base class of the matchers that compare the features of every two images.
class PairwiseMatcher : public FeatureMatcher {
 public:
  [[nodiscard]] std::vector<ImagePair> match(const std::vector<Image>& images) const override;

 protected:
  PairwiseMatcher(const MatchingSettings& settings, int seed) noexcept;

  /// Matches of two images that have features.
  [[nodiscard]] virtual std::vector<Match> match_pair(const DescriptorPool& pool, int i, int j) const = 0;

  /// The nearest feature of feature i is not farther than `limit` and clearly closer than the second
  /// one, by the rules of matchFeatures of MATLAB.
  [[nodiscard]] static bool is_clear(const ExactSearch::Pair& found, std::size_t i, float limit, double max_ratio);

  /// Keep the clear matches that are mutual. `best_of_second` holds the nearest feature of the first
  /// image for each of the second that has a clear match.
  [[nodiscard]] static std::vector<Match> mutual_matches(const ExactSearch::Pair& found,
                                                         std::span<const int> best_of_second, float limit,
                                                         double max_ratio);

  double max_ratio_;
  double threshold_;
  bool is_exhaustive_;
  int seed_;
};

}  // namespace autopanostitch

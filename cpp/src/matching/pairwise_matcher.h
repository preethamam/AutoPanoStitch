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
  /// Takes the values that all pairwise matchers need from the settings.
  /// @param settings Settings of the user; the needed values are copied.
  /// @param seed Seed of the random numbers.
  PairwiseMatcher(const MatchingSettings& settings, int seed) noexcept;

  /// Matches of two images that have features.
  /// @param pool Descriptors of all images.
  /// @param i First image.
  /// @param j Second image.
  /// @return The matches.
  [[nodiscard]] virtual std::vector<Match> match_pair(const DescriptorPool& pool, int i, int j) const = 0;

  /// The nearest feature of feature i is not farther than `limit` and clearly closer than the second
  /// one, by the rules of matchFeatures of MATLAB.
  /// @param found The two nearest features of each feature of the first image.
  /// @param i Feature of the first image.
  /// @param limit Largest distance of a match.
  /// @param max_ratio Limit of the ratio of the two distances.
  /// @return Whether the match can be kept.
  [[nodiscard]] static bool is_clear(const ExactSearch::Pair& found, std::size_t i, float limit, double max_ratio);

  /// Keep the clear matches that are mutual. `best_of_second` holds the nearest feature of the first
  /// image for each of the second that has a clear match.
  /// @param found The two nearest features of each feature of the first image.
  /// @param best_of_second Nearest feature of the first image, for each of the second.
  /// @param limit Largest distance of a match.
  /// @param max_ratio Limit of the ratio of the two distances.
  /// @return The matches.
  [[nodiscard]] static std::vector<Match> mutual_matches(const ExactSearch::Pair& found,
                                                         std::span<const int> best_of_second, float limit,
                                                         double max_ratio);

  double max_ratio_;
  double threshold_;
  bool is_exhaustive_;
  int seed_;
};

}  // namespace autopanostitch

#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "matching/pairwise_matcher.h"
#include "utils/random_stream.h"

namespace autopanostitch {

/// Compares the features of two images with own code (matchFeaturesScratch in the MATLAB version).
class OwnMatcher final : public PairwiseMatcher {
 public:
  /// `seed` is the one of the approximate search.
  /// @param settings Settings of the user; the needed values are copied.
  /// @param seed Seed of the random numbers.
  OwnMatcher(const MatchingSettings& settings, int seed);

 private:
  [[nodiscard]] std::vector<Match> match_pair(const DescriptorPool& pool, int i, int j) const override;
  /// Matches of descriptors made of numbers, with the search that the settings ask for.
  /// @param a Descriptors of the first image, one after another.
  /// @param b Descriptors of the second image, one after another.
  /// @param length Numbers per descriptor.
  /// @param random Random numbers for this pair of images.
  /// @return The matches, closest first.
  [[nodiscard]] std::vector<Match> match_numbers(std::span<const float> a, std::span<const float> b, int length,
                                                 RandomStream random) const;
  /// Matches of binary descriptors; the search is always exact.
  /// @param a Descriptors of the first image, one after another.
  /// @param b Descriptors of the second image, one after another.
  /// @param length Bytes per descriptor.
  /// @return The matches, closest first.
  [[nodiscard]] std::vector<Match> match_bits(std::span<const std::uint8_t> a, std::span<const std::uint8_t> b,
                                              int length) const;
  /// Ratio test and largest distance; then each feature of the second image keeps only its closest match.
  /// @param found The two nearest features of each feature of the first image.
  /// @param max_ratio Limit of the ratio of the two distances, in their unit.
  /// @return The matches, closest first.
  [[nodiscard]] std::vector<Match> keep_unique(const ExactSearch::Pair& found, double max_ratio) const;

  std::string search_;
};

}  // namespace autopanostitch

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
  OwnMatcher(const MatchingSettings& settings, int seed);

 private:
  [[nodiscard]] std::vector<Match> match_pair(const DescriptorPool& pool, int i, int j) const override;
  [[nodiscard]] std::vector<Match> match_numbers(std::span<const float> a, std::span<const float> b, int length,
                                                 RandomStream random) const;
  [[nodiscard]] std::vector<Match> match_bits(std::span<const std::uint8_t> a, std::span<const std::uint8_t> b,
                                              int length) const;
  [[nodiscard]] std::vector<Match> keep_unique(const ExactSearch::Pair& found, double max_ratio) const;

  std::string search_;
};

}  // namespace autopanostitch

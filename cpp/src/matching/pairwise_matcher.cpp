#include "matching/pairwise_matcher.h"

#include <tbb/parallel_for.h>

#include <cmath>

namespace autopanostitch {

PairwiseMatcher::PairwiseMatcher(const MatchingSettings& settings, int seed) noexcept
    : max_ratio_{settings.max_ratio},
      threshold_{settings.threshold},
      is_exhaustive_{settings.method.value() == "Exhaustive"},
      seed_{seed} {}

std::vector<ImagePair> PairwiseMatcher::match(const std::vector<Image>& images) const {
  const DescriptorPool pool{images};
  std::vector<ImagePair> pairs = ImagePair::all(static_cast<int>(images.size()));
  tbb::parallel_for(std::size_t{0}, pairs.size(), [&](std::size_t p) {
    ImagePair& pair = pairs[p];
    if (pool.count(pair.i) > 0 && pool.count(pair.j) > 0) pair.matches = match_pair(pool, pair.i, pair.j);
  });
  return pairs;
}

bool PairwiseMatcher::is_clear(const ExactSearch::Pair& found, std::size_t i, float limit, double max_ratio) {
  if (found.partner[i] < 0 || found.nearest[i] > limit) return false;
  if (max_ratio >= 1 || !std::isfinite(found.second[i])) return true;
  // MATLAB divides in single precision: a Hamming ratio of 24 / 40 is a little more than 0.6
  return found.second[i] >= 1e-6F && static_cast<double>(found.nearest[i] / found.second[i]) <= max_ratio;
}

std::vector<Match> PairwiseMatcher::mutual_matches(const ExactSearch::Pair& found, std::span<const int> best_of_second,
                                                   float limit, double max_ratio) {
  std::vector<Match> matches;
  for (std::size_t i = 0; i < found.partner.size(); ++i) {
    if (!is_clear(found, i, limit, max_ratio)) continue;
    const auto j = static_cast<std::size_t>(found.partner[i]);
    if (best_of_second[j] == static_cast<int>(i))
      matches.push_back({static_cast<std::uint32_t>(i), static_cast<std::uint32_t>(j)});
  }
  return matches;
}

}  // namespace autopanostitch

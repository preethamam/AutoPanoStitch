#include "utils/random_stream.h"

#include <algorithm>
#include <numeric>
#include <utility>

#include "autopanostitch/image_pair.h"

namespace autopanostitch {

RandomStream::RandomStream(std::uint64_t seed, std::uint64_t substream) noexcept : state_{seed} {
  state_ = next() ^ (substream * 0xD1342543DE82EF95ULL);
  state_ = next();
}

RandomStream RandomStream::for_pair(int seed, int i, int j) noexcept {
  return RandomStream{static_cast<std::uint64_t>(seed), 1 + ImagePair::number(i, j)};
}

std::uint64_t RandomStream::next() noexcept {  // SplitMix64
  state_ += 0x9E3779B97F4A7C15ULL;
  std::uint64_t z = state_;
  z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31U);
}

int RandomStream::below(int n) noexcept {
  // Multiplying the upper 32 bits is fast; its bias is below 1e-6 for all lists used here
  return static_cast<int>(((next() >> 32U) * static_cast<std::uint64_t>(n)) >> 32U);
}

double RandomStream::uniform() noexcept { return static_cast<double>(next() >> 11U) * 0x1.0p-53; }

void RandomStream::sample(int n, std::span<int> result) noexcept {
  for (std::size_t k = 0; k < result.size(); ++k) {
    do {
      result[k] = below(n);
    } while (std::find(result.begin(), result.begin() + static_cast<std::ptrdiff_t>(k), result[k]) !=
             result.begin() + static_cast<std::ptrdiff_t>(k));
  }
}

std::vector<int> RandomStream::permutation(int n, int count) {
  std::vector<int> all(static_cast<std::size_t>(n));
  std::iota(all.begin(), all.end(), 0);
  for (int k = 0; k < count; ++k)
    std::swap(all[static_cast<std::size_t>(k)], all[static_cast<std::size_t>(k + below(n - k))]);
  all.resize(static_cast<std::size_t>(count));
  return all;
}

}  // namespace autopanostitch

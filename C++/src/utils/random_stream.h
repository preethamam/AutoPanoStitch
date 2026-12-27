#pragma once

#include <cstdint>
#include <span>
#include <vector>

namespace autopanostitch {

/// Random numbers that are the same on every computer and with any number of threads.
class RandomStream {
 public:
  explicit RandomStream(std::uint64_t seed, std::uint64_t substream = 0) noexcept;

  /// Own stream of an image pair.
  [[nodiscard]] static RandomStream for_pair(int seed, int i, int j) noexcept;

  /// Whole number from 0 to n - 1.
  [[nodiscard]] int below(int n) noexcept;

  /// Number in [0, 1).
  [[nodiscard]] double uniform() noexcept;

  /// Different whole numbers from 0 to n - 1; for short lists.
  void sample(int n, std::span<int> result) noexcept;

  /// `count` different whole numbers from 0 to n - 1 in random order; for long lists.
  [[nodiscard]] std::vector<int> permutation(int n, int count);

 private:
  [[nodiscard]] std::uint64_t next() noexcept;

  std::uint64_t state_;
};

}  // namespace autopanostitch

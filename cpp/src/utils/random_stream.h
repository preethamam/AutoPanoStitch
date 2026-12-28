#pragma once

#include <cstdint>
#include <span>
#include <vector>

namespace autopanostitch {

/// Random numbers that are the same on every computer and with any number of threads.
class RandomStream {
 public:
  /// Different substreams of a seed give independent numbers.
  /// @param seed Start value.
  /// @param substream Number of the substream.
  explicit RandomStream(std::uint64_t seed, std::uint64_t substream = 0) noexcept;

  /// Own stream of an image pair.
  /// @param seed Seed from the settings.
  /// @param i First image.
  /// @param j Second image, larger than i.
  /// @return The stream.
  [[nodiscard]] static RandomStream for_pair(int seed, int i, int j) noexcept;

  /// Whole number from 0 to n - 1.
  /// @param n Number of possible values, at least 1.
  /// @return The random number.
  [[nodiscard]] int below(int n) noexcept;

  /// @return Number in [0, 1).
  [[nodiscard]] double uniform() noexcept;

  /// Different whole numbers from 0 to n - 1; for short lists.
  /// @param n Number of possible values, at least the length of the list.
  /// @param result List to fill.
  void sample(int n, std::span<int> result) noexcept;

  /// `count` different whole numbers from 0 to n - 1 in random order; for long lists.
  /// @param n Number of possible values.
  /// @param count Length of the list, at most n.
  /// @return The list.
  [[nodiscard]] std::vector<int> permutation(int n, int count);

 private:
  /// @return The next 64 random bits.
  [[nodiscard]] std::uint64_t next() noexcept;

  std::uint64_t state_;
};

}  // namespace autopanostitch

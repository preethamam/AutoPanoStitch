#pragma once

#include <cstdint>
#include <vector>

#include "autopanostitch/matrix.h"

namespace autopanostitch {

/// Two features that belong together: indices into the features of the images i and j.
struct Match {
  std::uint32_t i = 0;
  std::uint32_t j = 0;

  auto operator<=>(const Match&) const = default;
};

/// Two images with their matches; i < j.
struct ImagePair {
  int i = 0;
  int j = 0;
  std::vector<Match> matches{};
  /// Homography from image j to image i; only of verified pairs.
  Matrix3 homography = Matrix3::Identity();

  /// Position of a pair in the list of all pairs, which is sorted by j, then i.
  /// @param i First image.
  /// @param j Second image, larger than i.
  /// @return Position from 0.
  [[nodiscard]] static std::size_t number(int i, int j) noexcept {
    return static_cast<std::size_t>(i) + static_cast<std::size_t>(j) * static_cast<std::size_t>(j - 1) / 2;
  }

  /// All pairs of `count` images, without matches.
  /// @param count Number of images.
  /// @return count * (count - 1) / 2 pairs.
  [[nodiscard]] static std::vector<ImagePair> all(int count);
};

}  // namespace autopanostitch

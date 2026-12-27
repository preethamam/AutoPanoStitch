#pragma once

#include <array>
#include <cstdint>
#include <vector>

namespace autopanostitch {

/// Minimum cut between two groups of pixels of a rectangle, where each pixel is connected
/// to its four neighbors. It grows a tree from each side until they meet, as in Boykov and
/// Kolmogorov, "An Experimental Comparison of Min-Cut/Max-Flow Algorithms" (PAMI 2004).
class GridCut {
 public:
  GridCut(int height, int width);

  /// Cost to cut between a pixel and its right or lower neighbor.
  void connect_right(int pixel, int cost);
  void connect_down(int pixel, int cost);
  /// The pixel belongs to the first or the second side in any case.
  void fix(int pixel, bool to_first);

  void solve();
  /// Whether a pixel is on the first side; so are the pixels that neither side reaches.
  [[nodiscard]] bool is_first(int pixel) const noexcept { return tree_[static_cast<std::size_t>(pixel)] != second; }

 private:
  enum Tree : std::uint8_t { none, first, second };
  static constexpr std::int8_t root = 4;
  static constexpr std::int8_t orphan = 5;

  /// Whether there is a pixel in a direction (right, down, left, up).
  [[nodiscard]] bool is_inside(int pixel, int direction) const noexcept;
  [[nodiscard]] int neighbor(int pixel, int direction) const noexcept;
  /// Remaining capacity from a pixel to its neighbor in a direction.
  [[nodiscard]] int& capacity(int pixel, int direction) noexcept {
    return capacity_[static_cast<std::size_t>(pixel) * 4 + static_cast<std::size_t>(direction)];
  }
  /// Capacity along the flow between a pixel and its parent, or a future parent.
  [[nodiscard]] int toward(int pixel, int direction, Tree tree) noexcept;
  void augment(int from, int direction);
  void adopt(int pixel);
  /// Steps to the root, or -1 if the path is broken. The pixels of the path remember it, so
  /// that the next path can stop there until something changes.
  [[nodiscard]] int distance_to_root(int pixel);

  int height_;
  int width_;
  std::vector<int> capacity_;
  std::vector<Tree> tree_;
  std::vector<std::int8_t> parent_;  // direction, root or orphan
  std::vector<int> distance_;        // steps to the root at the time below
  std::vector<int> time_;
  int now_ = 0;
  std::vector<int> active_;
  std::vector<int> orphans_;
};

}  // namespace autopanostitch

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
  /// Rectangle without costs; pixel k is in row k / width.
  /// @param height Number of rows.
  /// @param width Number of columns.
  GridCut(int height, int width);

  /// Cost to cut between a pixel and its right or lower neighbor.
  /// @param pixel Position of the pixel, row by row.
  /// @param cost Cost of at least 0.
  void connect_right(int pixel, int cost);
  /// The same for the lower neighbor.
  /// @param pixel Position of the pixel, row by row.
  /// @param cost Cost of at least 0.
  void connect_down(int pixel, int cost);
  /// The pixel belongs to the first or the second side in any case.
  /// @param pixel Position of the pixel, row by row.
  /// @param to_first true: first side, false: second side.
  void fix(int pixel, bool to_first);

  /// Find the cut. All costs and fixed pixels have to be set before.
  void solve();
  /// Whether a pixel is on the first side; so are the pixels that neither side reaches.
  /// @param pixel Position of the pixel, row by row.
  /// @return Side of the pixel after solve().
  [[nodiscard]] bool is_first(int pixel) const noexcept { return tree_[static_cast<std::size_t>(pixel)] != second; }

 private:
  /// The tree that a pixel belongs to.
  enum Tree : std::uint8_t { none, first, second };
  static constexpr std::int8_t root = 4;
  static constexpr std::int8_t orphan = 5;

  /// Whether there is a pixel in a direction (right, down, left, up).
  /// @param pixel Position of the pixel, row by row.
  /// @param direction 0: right, 1: down, 2: left, 3: up.
  /// @return false: the pixel is at the border.
  [[nodiscard]] bool is_inside(int pixel, int direction) const noexcept;
  /// The pixel in a direction, which must exist.
  /// @param pixel Position of the pixel, row by row.
  /// @param direction 0: right, 1: down, 2: left, 3: up.
  /// @return Position of the neighbor.
  [[nodiscard]] int neighbor(int pixel, int direction) const noexcept;
  /// Remaining capacity from a pixel to its neighbor in a direction.
  /// @param pixel Position of the pixel, row by row.
  /// @param direction 0: right, 1: down, 2: left, 3: up.
  /// @return The capacity, which can be changed.
  [[nodiscard]] int& capacity(int pixel, int direction) noexcept {
    return capacity_[static_cast<std::size_t>(pixel) * 4 + static_cast<std::size_t>(direction)];
  }
  /// Capacity along the flow between a pixel and its parent, or a future parent.
  /// @param pixel Position of the pixel, row by row.
  /// @param direction 0: right, 1: down, 2: left, 3: up.
  /// @param tree Tree of the pixel.
  /// @return Capacity that is left.
  [[nodiscard]] int toward(int pixel, int direction, Tree tree) noexcept;
  /// Send as much flow as possible along the path through a pixel and its neighbor, where the trees meet.
  /// @param from Pixel of the first tree.
  /// @param direction Direction from it to the pixel of the second tree.
  void augment(int from, int direction);
  /// Find a new parent for a pixel that lost its connection to the root, or remove it from its tree.
  /// @param pixel Position of the pixel, row by row.
  void adopt(int pixel);
  /// Steps to the root, or -1 if the path is broken. The pixels of the path remember it, so
  /// that the next path can stop there until something changes.
  /// @param pixel Position of the pixel, row by row.
  /// @return Number of steps.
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

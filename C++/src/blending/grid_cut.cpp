#include "blending/grid_cut.h"

#include <algorithm>
#include <cstddef>
#include <limits>

namespace autopanostitch {

GridCut::GridCut(int height, int width)
    : height_{height},
      width_{width},
      capacity_(4 * static_cast<std::size_t>(height) * static_cast<std::size_t>(width), 0),
      tree_(capacity_.size() / 4, none),
      parent_(tree_.size(), orphan),
      distance_(tree_.size(), 0),
      time_(tree_.size(), 0) {}

int GridCut::neighbor(int pixel, int direction) const noexcept {
  const std::array<int, 4> step{1, width_, -1, -width_};
  return pixel + step[static_cast<std::size_t>(direction)];
}

bool GridCut::is_inside(int pixel, int direction) const noexcept {
  switch (direction) {
    case 0:
      return pixel % width_ < width_ - 1;
    case 1:
      return pixel / width_ < height_ - 1;
    case 2:
      return pixel % width_ > 0;
    default:
      return pixel >= width_;
  }
}

void GridCut::connect_right(int pixel, int cost) {
  capacity(pixel, 0) = cost;
  capacity(pixel + 1, 2) = cost;
}

void GridCut::connect_down(int pixel, int cost) {
  capacity(pixel, 1) = cost;
  capacity(pixel + width_, 3) = cost;
}

void GridCut::fix(int pixel, bool to_first) {
  tree_[static_cast<std::size_t>(pixel)] = to_first ? first : second;
  parent_[static_cast<std::size_t>(pixel)] = root;
  active_.push_back(pixel);
}

int GridCut::toward(int pixel, int direction, Tree tree) noexcept {
  // In the first tree the flow comes from the parent, in the second one it goes there
  return tree == first ? capacity(neighbor(pixel, direction), (direction + 2) % 4) : capacity(pixel, direction);
}

int GridCut::distance_to_root(int pixel) {
  int steps = 0;
  int at = pixel;
  for (;; ++steps) {
    const auto k = static_cast<std::size_t>(at);
    if (time_[k] == now_) {
      steps += distance_[k];
      break;
    }
    if (parent_[k] == root) break;
    if (parent_[k] == orphan) return -1;
    at = neighbor(at, parent_[k]);
  }
  const int result = steps;
  for (at = pixel;; --steps) {
    const auto k = static_cast<std::size_t>(at);
    if (time_[k] == now_) break;
    time_[k] = now_;
    distance_[k] = steps;
    if (parent_[k] == root) break;
    at = neighbor(at, parent_[k]);
  }
  return result;
}

void GridCut::augment(int from, int direction) {
  // Smallest capacity on the path root - from - to - root
  const int to = neighbor(from, direction);
  int flow = capacity(from, direction);
  const auto walk = [&](int pixel, Tree tree, const auto& visit) {
    while (parent_[static_cast<std::size_t>(pixel)] != root) {
      const int parent_direction = parent_[static_cast<std::size_t>(pixel)];
      const int next = neighbor(pixel, parent_direction);
      visit(pixel, parent_direction, tree);
      pixel = next;
    }
  };
  const auto find_smallest = [&](int pixel, int parent_direction, Tree tree) {
    flow = std::min(flow, toward(pixel, parent_direction, tree));
  };
  walk(from, first, find_smallest);
  walk(to, second, find_smallest);

  capacity(from, direction) -= flow;
  capacity(to, (direction + 2) % 4) += flow;
  const auto push = [&](int pixel, int parent_direction, Tree tree) {
    const int parent = neighbor(pixel, parent_direction);
    const int back = (parent_direction + 2) % 4;
    int& along = tree == first ? capacity(parent, back) : capacity(pixel, parent_direction);
    int& against = tree == first ? capacity(pixel, parent_direction) : capacity(parent, back);
    along -= flow;
    against += flow;
    if (along == 0) {
      parent_[static_cast<std::size_t>(pixel)] = orphan;
      orphans_.push_back(pixel);
    }
  };
  walk(from, first, push);
  walk(to, second, push);
}

void GridCut::adopt(int pixel) {
  const auto at = static_cast<std::size_t>(pixel);
  const Tree tree = tree_[at];
  int best = -1;
  int best_distance = std::numeric_limits<int>::max();
  for (int direction = 0; direction < 4; ++direction) {
    if (!is_inside(pixel, direction)) continue;
    const int other = neighbor(pixel, direction);
    if (tree_[static_cast<std::size_t>(other)] != tree || toward(pixel, direction, tree) <= 0) continue;
    const int distance = distance_to_root(other);
    if (distance < 0 || distance >= best_distance) continue;
    best = direction;
    best_distance = distance;
  }
  if (best >= 0) {
    parent_[at] = static_cast<std::int8_t>(best);
    distance_[at] = best_distance + 1;
    time_[at] = now_;
    return;
  }
  // No new parent: the pixel becomes free, and its children become orphans
  for (int direction = 0; direction < 4; ++direction) {
    if (!is_inside(pixel, direction)) continue;
    const int other = neighbor(pixel, direction);
    const auto at_other = static_cast<std::size_t>(other);
    if (tree_[at_other] != tree) continue;
    if (toward(pixel, direction, tree) > 0) active_.push_back(other);
    if (parent_[at_other] == (direction + 2) % 4) {
      parent_[at_other] = orphan;
      orphans_.push_back(other);
    }
  }
  tree_[at] = none;
}

void GridCut::solve() {
  std::size_t next = 0;
  while (next < active_.size()) {
    const int pixel = active_[next];
    const auto at = static_cast<std::size_t>(pixel);
    const Tree tree = tree_[at];
    if (tree == none) {
      ++next;
      continue;
    }
    bool has_met = false;
    for (int direction = 0; direction < 4 && !has_met; ++direction) {
      if (!is_inside(pixel, direction)) continue;
      const int other = neighbor(pixel, direction);
      const auto at_other = static_cast<std::size_t>(other);
      const int back = (direction + 2) % 4;
      if ((tree == first ? capacity(pixel, direction) : capacity(other, back)) <= 0) continue;
      if (tree_[at_other] == none) {
        tree_[at_other] = tree;
        parent_[at_other] = static_cast<std::int8_t>(back);
        distance_[at_other] = distance_[at] + 1;
        time_[at_other] = time_[at];
        active_.push_back(other);
      } else if (tree_[at_other] == tree) {
        if (time_[at_other] <= time_[at] && distance_[at_other] > distance_[at] + 1) {  // a shorter path to the root
          parent_[at_other] = static_cast<std::int8_t>(back);
          distance_[at_other] = distance_[at] + 1;
          time_[at_other] = time_[at];
        }
      } else {
        has_met = true;
        ++now_;
        if (tree == first) {
          augment(pixel, direction);
        } else {
          augment(other, back);
        }
        while (!orphans_.empty()) {
          const int lost = orphans_.back();
          orphans_.pop_back();
          adopt(lost);
        }
      }
    }
    if (!has_met) ++next;  // otherwise the same pixel can find more paths
    if (next > 1000000) {  // forget the pixels that are done
      active_.erase(active_.begin(), active_.begin() + static_cast<std::ptrdiff_t>(next));
      next = 0;
    }
  }
}

}  // namespace autopanostitch

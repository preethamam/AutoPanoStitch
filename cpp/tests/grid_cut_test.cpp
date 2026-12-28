#include "blending/grid_cut.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <queue>
#include <random>
#include <vector>

namespace autopanostitch {
namespace {

/// A random grid, and the largest flow through it by the slow method of Edmonds and Karp.
/// It equals the cost of the minimum cut.
class RandomGrid {
 public:
  /// Random costs, and some pixels that belong to a side in any case.
  /// @param height Number of rows.
  /// @param width Number of columns.
  /// @param seed Seed of the random numbers.
  RandomGrid(int height, int width, unsigned seed) : height_{height}, width_{width}, sides_(count(), 0) {
    std::mt19937 random{seed};
    for (int k = 0; k < static_cast<int>(count()); ++k) {
      if (k % width + 1 < width) edges_.push_back({k, k + 1, static_cast<int>(random() % 50)});
      if (k / width + 1 < height) edges_.push_back({k, k + width, static_cast<int>(random() % 50)});
      if (const auto chance = random() % 12; chance < 2) sides_[static_cast<std::size_t>(k)] = chance == 0 ? 1 : 2;
    }
    sides_.front() = 1;
    sides_.back() = 2;
  }

  /// Cut the grid with GridCut and check the fixed pixels.
  /// @return Sum of the costs along the cut.
  [[nodiscard]] int cut_cost() const {
    GridCut cut{height_, width_};
    for (const Edge& edge : edges_)
      edge.b == edge.a + 1 ? cut.connect_right(edge.a, edge.cost) : cut.connect_down(edge.a, edge.cost);
    for (std::size_t k = 0; k < count(); ++k)
      if (sides_[k] != 0) cut.fix(static_cast<int>(k), sides_[k] == 1);
    cut.solve();
    for (std::size_t k = 0; k < count(); ++k) {
      if (sides_[k] != 0) {
        EXPECT_EQ(cut.is_first(static_cast<int>(k)), sides_[k] == 1);
      }
    }
    int cost = 0;
    for (const Edge& edge : edges_) cost += cut.is_first(edge.a) != cut.is_first(edge.b) ? edge.cost : 0;
    return cost;
  }

  /// The flow from the first to the second side.
  /// @return The flow, which equals the cost of the best cut.
  [[nodiscard]] int largest_flow() const {
    const std::size_t nodes = count() + 2;
    std::vector<std::vector<int>> capacity(nodes, std::vector<int>(nodes, 0));
    for (const Edge& edge : edges_)
      capacity[static_cast<std::size_t>(edge.a)][static_cast<std::size_t>(edge.b)] =
          capacity[static_cast<std::size_t>(edge.b)][static_cast<std::size_t>(edge.a)] = edge.cost;
    for (std::size_t k = 0; k < count(); ++k) {
      if (sides_[k] == 1) capacity[count()][k] = 1000000;
      if (sides_[k] == 2) capacity[k][count() + 1] = 1000000;
    }
    int flow = 0;
    for (;;) {
      std::vector<std::size_t> parent(nodes, nodes);
      std::queue<std::size_t> open{{count()}};
      parent[count()] = count();
      while (!open.empty() && parent[count() + 1] == nodes) {
        const std::size_t node = open.front();
        open.pop();
        for (std::size_t next = 0; next < nodes; ++next) {
          if (parent[next] != nodes || capacity[node][next] == 0) continue;
          parent[next] = node;
          open.push(next);
        }
      }
      if (parent[count() + 1] == nodes) return flow;
      int step = 1000000;
      for (std::size_t node = count() + 1; node != count(); node = parent[node])
        step = std::min(step, capacity[parent[node]][node]);
      for (std::size_t node = count() + 1; node != count(); node = parent[node]) {
        capacity[parent[node]][node] -= step;
        capacity[node][parent[node]] += step;
      }
      flow += step;
    }
  }

 private:
  struct Edge {
    int a, b, cost;
  };
  /// @return Number of pixels.
  [[nodiscard]] std::size_t count() const {
    return static_cast<std::size_t>(height_) * static_cast<std::size_t>(width_);
  }

  int height_;
  int width_;
  std::vector<int> sides_;
  std::vector<Edge> edges_;
};

TEST(GridCutTest, FindsTheCheapestCut) {
  for (unsigned seed = 0; seed < 200; ++seed) {
    const RandomGrid grid{4 + static_cast<int>(seed % 7), 5 + static_cast<int>(seed % 5), seed};
    ASSERT_EQ(grid.cut_cost(), grid.largest_flow()) << "seed " << seed;
  }
}

}  // namespace
}  // namespace autopanostitch

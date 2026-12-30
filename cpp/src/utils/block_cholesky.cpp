#include "utils/block_cholesky.h"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <set>
#include <utility>

namespace autopanostitch {

BlockCholesky::BlockCholesky(const std::vector<Range>& images, const std::vector<std::array<int, 2>>& links)
    : rank_(images.size(), none) {
  std::vector<std::size_t> used;  // images with parameters
  std::vector<std::size_t> place(images.size(), none);
  for (std::size_t image = 0; image < images.size(); ++image) {
    if (images[image].first < 0) continue;
    place[image] = used.size();
    used.push_back(image);
  }
  std::vector<std::vector<std::size_t>> linked(used.size());
  for (const auto& [i, j] : links) {
    const std::size_t a = place[static_cast<std::size_t>(i)];
    const std::size_t b = place[static_cast<std::size_t>(j)];
    if (a == none || b == none || a == b) continue;
    linked[a].push_back(b);
    linked[b].push_back(a);
  }

  const std::vector<std::vector<std::size_t>> steps = eliminate(std::move(linked));
  for (std::size_t k = 0; k < steps.size(); ++k) rank_[used[steps[k].front()]] = k;
  std::size_t entries = 0;
  std::size_t largest = 0;
  for (const std::vector<std::size_t>& step : steps) {
    const Range& range = images[used[step.front()]];
    Panel panel{.first = static_cast<std::size_t>(range.first),
                .width = static_cast<std::size_t>(range.width),
                .start = entries,
                .blocks = {}};
    for (const std::size_t neighbor : step) panel.blocks.push_back({.rank = rank_[used[neighbor]]});
    std::ranges::sort(panel.blocks, {}, &Block::rank);
    for (Block& block : panel.blocks) {
      block.row_at = panel.height;
      panel.height += static_cast<std::size_t>(images[used[steps[block.rank].front()]].width);
    }
    entries += panel.height * panel.width;
    largest = std::max(largest, panel.height * panel.width);
    panels_.push_back(std::move(panel));
  }
  values_.resize(entries);
  turned_.resize(largest);
}

std::vector<std::vector<std::size_t>> BlockCholesky::eliminate(std::vector<std::vector<std::size_t>> linked) {
  std::set<std::pair<std::size_t, std::size_t>> queue;  // number of neighbors, image
  for (std::size_t a = 0; a < linked.size(); ++a) {
    std::ranges::sort(linked[a]);
    linked[a].erase(std::ranges::unique(linked[a]).begin(), linked[a].end());
    queue.emplace(linked[a].size(), a);
  }
  std::vector<std::vector<std::size_t>> steps;
  steps.reserve(linked.size());
  std::vector<std::size_t> merged;
  while (!queue.empty()) {
    const std::size_t best = queue.begin()->second;
    queue.erase(queue.begin());
    const std::vector<std::size_t> near = std::move(linked[best]);
    // Eliminating an image links all of its neighbors with each other
    for (const std::size_t a : near) {
      const std::size_t before = linked[a].size();
      merged.clear();
      std::ranges::set_union(linked[a], near, std::back_inserter(merged));
      std::erase_if(merged, [&](std::size_t b) { return b == a || b == best; });
      linked[a].assign(merged.begin(), merged.end());
      if (merged.size() == before) continue;
      queue.erase({before, a});
      queue.emplace(merged.size(), a);
    }
    std::vector<std::size_t> step{best};
    step.insert(step.end(), near.begin(), near.end());
    steps.push_back(std::move(step));
  }
  return steps;
}

void BlockCholesky::set_zero() { std::ranges::fill(values_, 0.0); }

void BlockCholesky::add(int a, int b, const Eigen::Ref<const Eigen::MatrixXd>& block) {
  const std::size_t row = rank_[static_cast<std::size_t>(a)];
  const std::size_t column = rank_[static_cast<std::size_t>(b)];
  if (row < column) return;
  const Panel& panel = panels_[column];
  const auto found = std::ranges::lower_bound(panel.blocks, row, {}, &Block::rank);
  double* to = values_.data() + panel.start + found->row_at * panel.width;
  for (Eigen::Index r = 0; r < block.rows(); ++r)
    for (Eigen::Index c = 0; c < block.cols(); ++c) *to++ += block(r, c);
}

bool BlockCholesky::solve(const Eigen::VectorXd& damping, Eigen::VectorXd& right) {
  factor_ = values_;
  for (const Panel& panel : panels_)
    for (std::size_t c = 0; c < panel.width; ++c)
      factor_[panel.start + c * panel.width + c] += damping[static_cast<Eigen::Index>(panel.first + c)];
  for (const Panel& panel : panels_) {
    if (!factor(panel)) return false;
    update(panel);
  }
  substitute(right);
  return true;
}

bool BlockCholesky::factor(const Panel& panel) {
  double* const values = factor_.data() + panel.start;
  for (std::size_t r = 0; r < panel.height; ++r) {
    double* const row = values + r * panel.width;
    for (std::size_t c = 0; c < std::min(r + 1, panel.width); ++c) {
      const double* const pivot = values + c * panel.width;
      double total = row[c];
      for (std::size_t p = 0; p < c; ++p) total -= row[p] * pivot[p];
      if (r != c) {
        row[c] = total / pivot[c];
      } else if (total > 0) {
        row[c] = std::sqrt(total);
      } else {
        return false;
      }
    }
  }
  return true;
}

void BlockCholesky::update(const Panel& panel) {
  const double* const values = factor_.data() + panel.start;
  for (std::size_t r = 0; r < panel.height; ++r)
    for (std::size_t c = 0; c < panel.width; ++c) turned_[c * panel.height + r] = values[r * panel.width + c];
  for (std::size_t b = 1; b < panel.blocks.size(); ++b) {
    const Panel& other = panels_[panel.blocks[b].rank];
    auto target = other.blocks.begin();
    for (std::size_t a = b; a < panel.blocks.size(); ++a) {
      const std::size_t rank = panel.blocks[a].rank;
      while (target->rank != rank) ++target;  // the other panel has all of these blocks
      const double* from = values + panel.blocks[a].row_at * panel.width;
      double* to = factor_.data() + other.start + target->row_at * other.width;
      for (std::size_t r = 0; r < panels_[rank].width; ++r, from += panel.width, to += other.width)
        for (std::size_t p = 0; p < panel.width; ++p) {
          const double* const source = turned_.data() + p * panel.height + panel.blocks[b].row_at;
          for (std::size_t c = 0; c < other.width; ++c) to[c] -= from[p] * source[c];
        }
    }
  }
}

void BlockCholesky::substitute(Eigen::VectorXd& right) const {
  double* const x = right.data();
  for (const Panel& panel : panels_) {
    const double* row = factor_.data() + panel.start;
    double* const own = x + panel.first;
    for (std::size_t r = 0; r < panel.width; ++r, row += panel.width) {
      for (std::size_t c = 0; c < r; ++c) own[r] -= row[c] * own[c];
      own[r] /= row[r];
    }
    for (std::size_t b = 1; b < panel.blocks.size(); ++b) {
      const Panel& other = panels_[panel.blocks[b].rank];
      for (std::size_t r = 0; r < other.width; ++r, row += panel.width)
        for (std::size_t c = 0; c < panel.width; ++c) x[other.first + r] -= row[c] * own[c];
    }
  }
  for (std::size_t k = panels_.size(); k-- > 0;) {
    const Panel& panel = panels_[k];
    const double* const values = factor_.data() + panel.start;
    double* const own = x + panel.first;
    for (std::size_t b = 1; b < panel.blocks.size(); ++b) {
      const Panel& other = panels_[panel.blocks[b].rank];
      const double* row = values + panel.blocks[b].row_at * panel.width;
      for (std::size_t r = 0; r < other.width; ++r, row += panel.width)
        for (std::size_t c = 0; c < panel.width; ++c) own[c] -= row[c] * x[other.first + r];
    }
    for (std::size_t r = panel.width; r-- > 0;) {
      const double* const row = values + r * panel.width;
      own[r] /= row[r];
      for (std::size_t c = 0; c < r; ++c) own[c] -= row[c] * own[r];
    }
  }
}

}  // namespace autopanostitch

#include "matching/kd_tree.h"

#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>

#include <algorithm>
#include <array>
#include <limits>
#include <numeric>

namespace autopanostitch {

KdTree::KdTree(std::span<const float> points, int length)
    : length_{length}, order_(points.size() / static_cast<std::size_t>(length)) {
  std::iota(order_.begin(), order_.end(), 0);
  if (!order_.empty()) build(points, 0, static_cast<int>(order_.size()));
}

int KdTree::widest_dimension(std::span<const float> points, int first, int last) const {
  // The largest variance of up to 100 rows
  const int samples = std::min(last - first, 100);
  const int step = (last - first) / samples;
  const auto length = static_cast<std::size_t>(length_);
  std::vector<float> sum(length);
  std::vector<float> squares(length);
  for (int k = 0; k < samples; ++k) {
    const float* point =
        points.data() + static_cast<std::size_t>(order_[static_cast<std::size_t>(first + k * step)]) * length;
    for (std::size_t d = 0; d < length; ++d) {
      sum[d] += point[d];
      squares[d] += point[d] * point[d];
    }
  }
  for (std::size_t d = 0; d < length; ++d) squares[d] -= sum[d] * sum[d] / static_cast<float>(samples);
  return static_cast<int>(std::ranges::max_element(squares) - squares.begin());
}

int KdTree::build(std::span<const float> points, int first, int last) {
  const auto number = nodes_.size();
  const auto length = static_cast<std::size_t>(length_);
  nodes_.push_back({.first = first, .count = last - first});
  if (last - first <= bucket_size) {
    constexpr float far = 1e10F;  // empty places
    const std::size_t at = buckets_.size();
    nodes_[number].left = static_cast<int>(at / (bucket_size * length));
    buckets_.resize(at + bucket_size * length, far);
    for (int k = first; k < last; ++k)
      for (std::size_t d = 0; d < length; ++d)
        buckets_[at + d * bucket_size + static_cast<std::size_t>(k - first)] =
            points[static_cast<std::size_t>(order_[static_cast<std::size_t>(k)]) * length + d];
    return static_cast<int>(number);
  }

  // Split at the median
  const int dimension = widest_dimension(points, first, last);
  const auto value = [&](int row) {
    return points[static_cast<std::size_t>(row) * length + static_cast<std::size_t>(dimension)];
  };
  const int middle = first + (last - first) / 2;
  std::nth_element(order_.begin() + first, order_.begin() + middle, order_.begin() + last,
                   [&](int a, int b) { return value(a) < value(b); });
  const float split = value(order_[static_cast<std::size_t>(middle)]);
  const int left = build(points, first, middle);
  const int right = build(points, middle, last);
  Node& node = nodes_[number];
  node.dimension = dimension;
  node.split = split;
  node.left = left;
  node.right = right;
  return static_cast<int>(number);
}

void KdTree::compare(const Node& bucket, const float* query, Best& best) const {
  // One dimension after the other, so that the compiler compares all rows at once
  std::array<float, bucket_size> distance{};
  const float* rows =
      buckets_.data() + static_cast<std::size_t>(bucket.left) * bucket_size * static_cast<std::size_t>(length_);
  for (int d = 0; d < length_; ++d, rows += bucket_size)
    for (std::size_t k = 0; k < bucket_size; ++k) {
      const float difference = query[d] - rows[k];
      distance[k] += difference * difference;
    }
  for (int k = 0; k < bucket.count; ++k) {
    const float value = distance[static_cast<std::size_t>(k)];
    if (value < best.nearest) {
      best = {order_[static_cast<std::size_t>(bucket.first + k)], value, best.nearest};
    } else if (value < best.second) {
      best.second = value;
    }
  }
}

KdTree::Best KdTree::search(const float* query, std::vector<Branch>& open) const {
  constexpr float infinity = std::numeric_limits<float>::infinity();
  const auto is_farther = [](const Branch& a, const Branch& b) { return a.bound > b.bound; };
  Best best{0, infinity, infinity};
  open.assign(1, {0, 0});
  for (int checks = 0; checks < max_checks && !open.empty();) {
    const Branch next = open.front();
    std::ranges::pop_heap(open, is_farther);
    open.pop_back();
    if (next.bound >= best.second) break;  // the others are even farther away
    const Node* node = &nodes_[static_cast<std::size_t>(next.node)];
    while (node->dimension >= 0) {
      const float offset = query[node->dimension] - node->split;
      const float bound = next.bound + offset * offset;
      if (bound < best.second) {
        open.push_back({bound, offset < 0 ? node->right : node->left});
        std::ranges::push_heap(open, is_farther);
      }
      node = &nodes_[static_cast<std::size_t>(offset < 0 ? node->left : node->right)];
    }
    compare(*node, query, best);
    checks += node->count;
  }
  return best;
}

ExactSearch::Pair KdTree::two_nearest(std::span<const float> queries) const {
  const std::size_t count = queries.size() / static_cast<std::size_t>(length_);
  ExactSearch::Pair result{std::vector<int>(count), std::vector<float>(count), std::vector<float>(count)};
  if (nodes_.empty()) {
    std::ranges::fill(result.nearest, std::numeric_limits<float>::infinity());
    std::ranges::fill(result.second, std::numeric_limits<float>::infinity());
    return result;
  }
  tbb::parallel_for(tbb::blocked_range<std::size_t>(0, count, 64), [&](const tbb::blocked_range<std::size_t>& part) {
    std::vector<Branch> open;
    for (std::size_t q = part.begin(); q < part.end(); ++q) {
      const Best best = search(queries.data() + q * static_cast<std::size_t>(length_), open);
      result.partner[q] = best.partner;
      result.nearest[q] = best.nearest;
      result.second[q] = best.second;
    }
  });
  return result;
}

}  // namespace autopanostitch

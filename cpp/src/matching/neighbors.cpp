#include "matching/neighbors.h"

#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>

#include <Eigen/Core>
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>

namespace autopanostitch {

DescriptorPool::DescriptorPool(const std::vector<Image>& images) {
  for (const Image& image : images) {
    const Descriptors& descriptors = image.features.descriptors;
    first_.push_back(first_.back() + static_cast<int>(descriptors.count()));
    if (descriptors.count() == 0) continue;
    length_ = descriptors.length;
    is_binary_ = descriptors.is_binary;
  }
  const std::size_t size = static_cast<std::size_t>(count()) * static_cast<std::size_t>(length_);
  (is_binary_ ? bits_.resize(size) : numbers_.resize(size));

  tbb::parallel_for(0, this->images(), [&](int i) {
    const Descriptors& descriptors = images[static_cast<std::size_t>(i)].features.descriptors;
    const std::size_t at = static_cast<std::size_t>(first(i)) * static_cast<std::size_t>(length_);
    if (descriptors.count() == 0) return;
    if (is_binary_) {
      std::ranges::copy(descriptors.bits, bits_.begin() + static_cast<std::ptrdiff_t>(at));
      return;
    }
    using Row = Eigen::Map<Eigen::VectorXf>;
    using ConstRow = Eigen::Map<const Eigen::VectorXf>;
    const auto length = static_cast<std::size_t>(length_);
    for (std::size_t k = 0; k < descriptors.count(); ++k) {
      const ConstRow from{descriptors.numbers.data() + k * length, length_};
      Row{numbers_.data() + at + k * length, length_} =
          from / std::sqrt(from.squaredNorm() + std::numeric_limits<float>::epsilon());
    }
  });
}

std::vector<std::uint32_t> DescriptorPool::padded_bits(int& words) const {
  words = (length_ + 31) / 32 * 8;
  std::vector<std::uint32_t> result(static_cast<std::size_t>(count()) * static_cast<std::size_t>(words), 0);
  for (int k = 0; k < count(); ++k)
    std::memcpy(result.data() + static_cast<std::size_t>(k) * static_cast<std::size_t>(words), bits(k),
                static_cast<std::size_t>(length_));
  return result;
}

int ExactSearch::hamming_distance(const std::uint8_t* a, const std::uint8_t* b, int length) noexcept {
  int distance = 0;
  int at = 0;
  for (; at + 8 <= length; at += 8) {
    std::uint64_t x = 0;
    std::uint64_t y = 0;
    std::memcpy(&x, a + at, 8);
    std::memcpy(&y, b + at, 8);
    distance += std::popcount(x ^ y);
  }
  for (; at < length; ++at) distance += std::popcount(static_cast<unsigned>(a[at] ^ b[at]));
  return distance;
}

void ExactSearch::insert(int descriptor, float value, int k, int* index, float* distance) noexcept {
  if (value >= distance[k - 1]) return;
  int at = k - 1;
  for (; at > 0 && distance[at - 1] > value; --at) {
    distance[at] = distance[at - 1];
    index[at] = index[at - 1];
  }
  distance[at] = value;
  index[at] = descriptor;
}

Neighbors ExactSearch::hamming(const DescriptorPool& pool, int k) {
  const int count = pool.count();
  Neighbors result{.k = k};
  result.index.assign(static_cast<std::size_t>(count) * static_cast<std::size_t>(k), -1);
  result.distance.assign(result.index.size(), std::numeric_limits<float>::infinity());

  tbb::parallel_for(tbb::blocked_range<int>(0, count, 64), [&](const tbb::blocked_range<int>& queries) {
    for (int q = queries.begin(); q < queries.end(); ++q) {
      int* index = result.index.data() + static_cast<std::ptrdiff_t>(q) * k;
      float* distance = result.distance.data() + static_cast<std::ptrdiff_t>(q) * k;
      const std::uint8_t* query = pool.bits(q);
      for (int r = 0; r < count; ++r) {
        insert(r, static_cast<float>(hamming_distance(query, pool.bits(r), pool.length())), k, index, distance);
      }
    }
  });
  return result;
}

Neighbors ExactSearch::euclidean(const DescriptorPool& pool, int k) {
  using RowMatrix = Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
  constexpr int most_references = 2048;  // whose distances to one block of queries fit into the cache
  const int count = pool.count();
  Neighbors result{.k = k};
  result.index.assign(static_cast<std::size_t>(count) * static_cast<std::size_t>(k), -1);
  result.distance.assign(result.index.size(), std::numeric_limits<float>::infinity());
  if (count == 0) return result;
  const Eigen::Map<const RowMatrix> all{pool.numbers(0), count, pool.length()};
  const Eigen::VectorXf squares = all.rowwise().squaredNorm();

  tbb::parallel_for(tbb::blocked_range<int>(0, count, 128), [&](const tbb::blocked_range<int>& queries) {
    const auto rows = static_cast<Eigen::Index>(queries.size());
    RowMatrix distances;
    for (int first = 0; first < count; first += most_references) {
      const int references = std::min(most_references, count - first);
      distances.noalias() = -2 * all.middleRows(queries.begin(), rows) * all.middleRows(first, references).transpose();
      for (Eigen::Index row = 0; row < rows; ++row) {
        const std::ptrdiff_t q = queries.begin() + row;
        int* index = result.index.data() + q * k;
        float* distance = result.distance.data() + q * k;
        for (int r = 0; r < references; ++r) {
          const float value = distances(row, r) + squares[first + r] + squares[q];
          insert(first + r, std::max(value, 0.0F), k, index, distance);
        }
      }
    }
  });
  return result;
}

ExactSearch::Pair ExactSearch::two_nearest(std::span<const float> a, std::span<const float> b, int length) {
  using RowMatrix = Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
  const auto rows_a = static_cast<Eigen::Index>(a.size()) / length;
  const auto rows_b = static_cast<Eigen::Index>(b.size()) / length;
  const Eigen::Map<const RowMatrix> all_a{a.data(), rows_a, length};
  const Eigen::Map<const RowMatrix> all_b{b.data(), rows_b, length};
  const Eigen::VectorXf squares_b = all_b.rowwise().squaredNorm();
  Pair result;
  result.partner.assign(static_cast<std::size_t>(rows_a), 0);
  result.nearest.assign(result.partner.size(), std::numeric_limits<float>::infinity());
  result.second = result.nearest;

  tbb::parallel_for(tbb::blocked_range<Eigen::Index>(0, rows_a, 256),
                    [&](const tbb::blocked_range<Eigen::Index>& part) {
                      const auto block = all_a.middleRows(part.begin(), static_cast<Eigen::Index>(part.size()));
                      RowMatrix distances{block.rows(), rows_b};
                      distances.noalias() = -2 * block * all_b.transpose();
                      for (Eigen::Index row = 0; row < block.rows(); ++row) {
                        auto line = distances.row(row);
                        line += squares_b.transpose();
                        line.array() += block.row(row).squaredNorm();
                        const auto at = static_cast<std::size_t>(part.begin() + row);
                        Eigen::Index best = 0;
                        result.nearest[at] = std::max(line.minCoeff(&best), 0.0F);
                        result.partner[at] = static_cast<int>(best);
                        if (rows_b < 2) continue;
                        line[best] = std::numeric_limits<float>::infinity();
                        result.second[at] = std::max(line.minCoeff(), 0.0F);
                      }
                    });
  return result;
}

ExactSearch::Pair ExactSearch::two_nearest_bits(std::span<const std::uint8_t> a, std::span<const std::uint8_t> b,
                                                int length) {
  const int rows_a = static_cast<int>(a.size()) / length;
  const int rows_b = static_cast<int>(b.size()) / length;
  Pair result;
  result.partner.assign(static_cast<std::size_t>(rows_a), 0);
  result.nearest.assign(result.partner.size(), std::numeric_limits<float>::infinity());
  result.second = result.nearest;
  tbb::parallel_for(tbb::blocked_range<int>(0, rows_a, 64), [&](const tbb::blocked_range<int>& part) {
    for (int row = part.begin(); row < part.end(); ++row) {
      const auto at = static_cast<std::size_t>(row);
      const std::uint8_t* query = a.data() + static_cast<std::ptrdiff_t>(row) * length;
      for (int k = 0; k < rows_b; ++k) {
        const auto value =
            static_cast<float>(hamming_distance(query, b.data() + static_cast<std::ptrdiff_t>(k) * length, length));
        if (value < result.nearest[at]) {
          result.second[at] = result.nearest[at];
          result.nearest[at] = value;
          result.partner[at] = k;
        } else if (value < result.second[at]) {
          result.second[at] = value;
        }
      }
    }
  });
  return result;
}

}  // namespace autopanostitch

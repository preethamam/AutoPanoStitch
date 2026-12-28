#include "matching/own_matcher.h"

#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <limits>

#include "matching/kd_tree.h"

namespace autopanostitch {
namespace {

using RowMatrix = Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

/// Projects descriptors onto the principal components of one of the two sets.
class PrincipalComponents {
 public:
  static constexpr int count = 48;

  /// Finds the 48 directions with the largest variance.
  /// @param points One descriptor per row.
  explicit PrincipalComponents(const Eigen::Ref<const RowMatrix>& points) : center_{points.colwise().mean()} {
    const RowMatrix centered = points.rowwise() - center_;
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXf> solver{centered.transpose() * centered};
    basis_ = solver.eigenvectors().rightCols(count);
  }

  /// Coordinates with unit length.
  /// @param points One descriptor per row.
  /// @return 48 numbers per row.
  [[nodiscard]] RowMatrix project(const Eigen::Ref<const RowMatrix>& points) const {
    RowMatrix result = (points.rowwise() - center_) * basis_;
    for (Eigen::Index row = 0; row < result.rows(); ++row)
      result.row(row) /= result.row(row).norm() + std::numeric_limits<float>::epsilon();
    return result;
  }

 private:
  Eigen::RowVectorXf center_;
  Eigen::MatrixXf basis_;
};

}  // namespace

OwnMatcher::OwnMatcher(const MatchingSettings& settings, int seed)
    : PairwiseMatcher{settings, seed}, search_{settings.nearest_neighbor.value()} {}

std::vector<Match> OwnMatcher::match_pair(const DescriptorPool& pool, int i, int j) const {
  const auto size = [&](int image) {
    return static_cast<std::size_t>(pool.count(image)) * static_cast<std::size_t>(pool.length());
  };
  if (pool.is_binary())
    return match_bits({pool.bits(pool.first(i)), size(i)}, {pool.bits(pool.first(j)), size(j)}, pool.length());
  return match_numbers({pool.numbers(pool.first(i)), size(i)}, {pool.numbers(pool.first(j)), size(j)}, pool.length(),
                       RandomStream::for_pair(seed_, i, j));
}

std::vector<Match> OwnMatcher::match_numbers(std::span<const float> a, std::span<const float> b, int length,
                                             RandomStream random) const {
  ExactSearch::Pair found;
  if (is_exhaustive_) {
    found = ExactSearch::two_nearest(a, b, length);
  } else if (search_ == "kdtree") {
    found = KdTree{b, length}.two_nearest(a);
  } else if (search_ == "pca2nn" && length > PrincipalComponents::count) {
    const Eigen::Map<const RowMatrix> rows_a{a.data(), static_cast<Eigen::Index>(a.size()) / length, length};
    const Eigen::Map<const RowMatrix> rows_b{b.data(), static_cast<Eigen::Index>(b.size()) / length, length};
    const PrincipalComponents components{rows_b};
    const RowMatrix short_a = components.project(rows_a);
    const RowMatrix short_b = components.project(rows_b);
    found = ExactSearch::two_nearest({short_a.data(), static_cast<std::size_t>(short_a.size())},
                                     {short_b.data(), static_cast<std::size_t>(short_b.size())},
                                     PrincipalComponents::count);
  } else {
    // A random part of the second image, if it has very many features
    constexpr int largest = 12000;
    const int count = static_cast<int>(b.size()) / length;
    if (search_ != "subsetpdist2" || count <= largest) {
      found = ExactSearch::two_nearest(a, b, length);
    } else {
      const std::vector<int> chosen = random.permutation(count, largest);
      std::vector<float> part;
      part.reserve(static_cast<std::size_t>(largest) * static_cast<std::size_t>(length));
      for (const int row : chosen) {
        const auto from = b.begin() + static_cast<std::ptrdiff_t>(row) * length;
        part.insert(part.end(), from, from + length);
      }
      found = ExactSearch::two_nearest(a, part, length);
      for (int& partner : found.partner) partner = chosen[static_cast<std::size_t>(partner)];
    }
  }
  return keep_unique(found, max_ratio_ * max_ratio_);  // squared distances
}

std::vector<Match> OwnMatcher::match_bits(std::span<const std::uint8_t> a, std::span<const std::uint8_t> b,
                                          int length) const {
  ExactSearch::Pair found = ExactSearch::two_nearest_bits(a, b, length);
  const auto bits = static_cast<float>(8 * length);
  for (std::size_t k = 0; k < found.nearest.size(); ++k) {
    if (!std::isfinite(found.second[k]) || found.second[k] == 0) found.second[k] = bits;
    found.nearest[k] *= 100 / bits;  // percent
    found.second[k] *= 100 / bits;
  }
  return keep_unique(found, max_ratio_);
}

std::vector<Match> OwnMatcher::keep_unique(const ExactSearch::Pair& found, double max_ratio) const {
  std::vector<std::size_t> kept;
  for (std::size_t k = 0; k < found.nearest.size(); ++k)
    if (std::isfinite(found.second[k]) && found.nearest[k] <= max_ratio * found.second[k] &&
        found.nearest[k] <= threshold_)
      kept.push_back(k);
  std::ranges::stable_sort(kept, {}, [&](std::size_t k) { return found.nearest[k]; });
  // Only the closest match of each feature of the second image
  std::vector<Match> matches;
  std::vector<char> is_used(
      static_cast<std::size_t>(found.partner.empty() ? 0 : 1 + *std::ranges::max_element(found.partner)));
  for (const std::size_t k : kept) {
    char& used = is_used[static_cast<std::size_t>(found.partner[k])];
    if (used != 0) continue;
    used = 1;
    matches.push_back({static_cast<std::uint32_t>(k), static_cast<std::uint32_t>(found.partner[k])});
  }
  return matches;
}

}  // namespace autopanostitch

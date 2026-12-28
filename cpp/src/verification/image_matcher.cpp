#include "autopanostitch/image_matcher.h"

#include <tbb/parallel_for.h>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <queue>
#include <utility>

#include "utils/random_stream.h"
#include "verification/outlier_filter.h"

namespace autopanostitch {
namespace {

/// Recognizes two images that really show the same, from copies of a quarter of the size.
class Similarity {
 public:
  /// Nothing is computed before the first question.
  /// @param images Images of the set; they must exist as long as this object.
  explicit Similarity(const std::vector<Image>& images) : images_{images}, small_(images.size()) {}

  /// Correlation of the brightness of two images of the same size.
  /// @param i First image.
  /// @param j Second image.
  /// @return -1 ... 1; 1 for the same picture.
  [[nodiscard]] double correlation(int i, int j) {
    const Eigen::ArrayXf& a = small(i);
    const Eigen::ArrayXf& b = small(j);
    const Eigen::ArrayXf x = a - a.mean();
    const Eigen::ArrayXf y = b - b.mean();
    return (x * y).sum() / std::sqrt(x.square().sum() * y.square().sum());
  }

 private:
  /// Reduced copy of an image; it is kept for the next question.
  /// @param image Position of the image.
  /// @return Mean brightness of each block of 4 x 4 pixels.
  [[nodiscard]] const Eigen::ArrayXf& small(int image) {
    Eigen::ArrayXf& result = small_[static_cast<std::size_t>(image)];
    if (result.size() > 0) return result;
    const Raster gray = images_[static_cast<std::size_t>(image)].pixels.gray();
    constexpr int block = 4;
    const int height = (gray.height() + block - 1) / block;
    const int width = (gray.width() + block - 1) / block;
    result = Eigen::ArrayXf::Zero(static_cast<Eigen::Index>(height) * width);
    Eigen::ArrayXf count = result;
    for (int y = 0; y < gray.height(); ++y) {
      const std::uint8_t* row = gray.row(y);
      for (int x = 0; x < gray.width(); ++x) {
        const Eigen::Index at = static_cast<Eigen::Index>(y / block) * width + x / block;
        result[at] += row[x];
        ++count[at];
      }
    }
    result /= count;
    return result;
  }

  const std::vector<Image>& images_;
  std::vector<Eigen::ArrayXf> small_;
};

}  // namespace

ImageMatcher::ImageMatcher(const VerificationSettings& settings)
    : max_candidates_{settings.max_candidates},
      seed_{settings.seed},
      estimator_{HomographyEstimator::create(settings)} {}

ImageMatcher::Result ImageMatcher::match(const std::vector<Image>& images, std::vector<ImagePair> pairs,
                                         MessageLog& log) const {
  const int count = static_cast<int>(images.size());
  // Captions and logos printed on the images must not align them
  drop_static_matches(pairs, images, log);
  const std::size_t all = pairs.size();
  Result result;
  result.candidates = select_candidates(std::move(pairs), count);
  log.add(
      "Image matching | Top-m filtering: {} pairs instead of {} pairwise image matches ({:.1f}% reduction)\n",
      result.candidates.size(), all,
      100 * (1 - static_cast<double>(result.candidates.size()) / static_cast<double>(std::max<std::size_t>(all, 1))));
  std::erase_if(result.candidates, [](const ImagePair& pair) { return pair.matches.size() < 4; });

  std::vector<Verified> verified(result.candidates.size());
  tbb::parallel_for(std::size_t{0}, verified.size(),
                    [&](std::size_t p) { verified[p] = verify(result.candidates[p], images); });
  std::erase_if(verified, [](const Verified& pair) { return !pair.is_accepted; });
  result.links = close_loops(std::move(verified), count, log);
  result.components = connected_components(result.links, count);
  return result;
}

void ImageMatcher::drop_static_matches(std::vector<ImagePair>& pairs, const std::vector<Image>& images,
                                       MessageLog& log) {
  constexpr float max_shift = 1;          // pixels; a static match moves less than this
  constexpr std::size_t min_static = 8;   // fewer static matches cannot link two images
  constexpr double min_similarity = 0.9;  // correlation of two images that really coincide
  Similarity similarity{images};
  int changed = 0;
  std::size_t dropped = 0;
  for (ImagePair& pair : pairs) {
    const Image& a = images[static_cast<std::size_t>(pair.i)];
    const Image& b = images[static_cast<std::size_t>(pair.j)];
    if (pair.matches.size() < min_static || a.pixels.height() != b.pixels.height() ||
        a.pixels.width() != b.pixels.width())
      continue;
    const auto is_static = [&](const Match& match) {
      const Keypoint& p = a.features.keypoints[match.i];
      const Keypoint& q = b.features.keypoints[match.j];
      return std::hypot(p.x - q.x, p.y - q.y) < max_shift;
    };
    if (static_cast<std::size_t>(std::ranges::count_if(pair.matches, is_static)) < min_static) continue;
    if (!(similarity.correlation(pair.i, pair.j) < min_similarity)) continue;
    dropped += std::erase_if(pair.matches, is_static);
    ++changed;
  }
  if (changed > 0)
    log.add("Image matching | Ignored {} static matches (caption or logo) in {} image pairs\n", dropped, changed);
}

std::vector<ImagePair> ImageMatcher::select_candidates(std::vector<ImagePair> pairs, int image_count) const {
  const auto count = static_cast<std::size_t>(image_count);
  std::vector<std::size_t> matches(count * count, 0);
  for (const ImagePair& pair : pairs) {
    const auto i = static_cast<std::size_t>(pair.i);
    const auto j = static_cast<std::size_t>(pair.j);
    matches[i * count + j] = matches[j * count + i] = pair.matches.size();
  }
  std::vector<char> is_candidate(count * count, 0);
  std::vector<std::size_t> order(count);
  for (std::size_t i = 0; i < count; ++i) {
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::ranges::stable_sort(order, std::greater{}, [&](std::size_t j) { return matches[i * count + j]; });
    for (std::size_t k = 0; k < std::min(static_cast<std::size_t>(max_candidates_), count - 1); ++k)
      is_candidate[i * count + order[k]] = is_candidate[order[k] * count + i] = 1;
  }
  std::erase_if(pairs, [&](const ImagePair& pair) {
    return is_candidate[static_cast<std::size_t>(pair.i) * count + static_cast<std::size_t>(pair.j)] == 0;
  });
  return pairs;
}

ImageMatcher::Verified ImageMatcher::verify(const ImagePair& pair, const std::vector<Image>& images) const {
  const Image& first = images[static_cast<std::size_t>(pair.i)];
  const Image& second = images[static_cast<std::size_t>(pair.j)];
  const auto points_of = [&](const std::vector<Match>& matches) {
    PointPairs points{Eigen::Matrix2Xd(2, matches.size()), Eigen::Matrix2Xd(2, matches.size())};
    for (std::size_t k = 0; k < matches.size(); ++k) {
      const Keypoint& to = first.features.keypoints[matches[k].i];
      const Keypoint& from = second.features.keypoints[matches[k].j];
      points.to.col(static_cast<Eigen::Index>(k)) << to.x, to.y;
      points.from.col(static_cast<Eigen::Index>(k)) << from.x, from.y;
    }
    return points;
  };
  const auto keep = [](const std::vector<Match>& matches, const std::vector<char>& flags, char wanted) {
    std::vector<Match> kept;
    for (std::size_t k = 0; k < matches.size(); ++k)
      if (flags[k] == wanted) kept.push_back(matches[k]);
    return kept;
  };
  const auto count_different = [](std::vector<Match> matches) {
    std::ranges::sort(matches);
    return static_cast<double>(std::ranges::unique(matches).begin() - matches.begin());
  };

  Verified result;
  RandomStream random = RandomStream::for_pair(seed_, pair.i, pair.j);
  const std::optional<Homography> found = estimator_->estimate(points_of(pair.matches), random);
  if (!found) return result;
  std::vector<Match> matches = keep(pair.matches, found->is_inlier, 1);
  Matrix3 homography = found->matrix;
  if (static_cast<double>(matches.size()) <= 8 + 0.3 * static_cast<double>(pair.matches.size())) {
    // Count each match once, in case the matcher lists it twice
    const double inliers = count_different(matches);
    result.is_weak = inliers >= 30 && inliers > 8 + 0.1 * count_different(pair.matches);
    if (!result.is_weak) return result;
  }

  // Drop wrong matches that the homography bent itself to fit
  const int long_side =
      std::max({first.pixels.height(), first.pixels.width(), second.pixels.height(), second.pixels.width()});
  const std::vector<char> is_extreme = OutlierFilter::find_extreme(points_of(matches), long_side);
  const auto extreme = std::ranges::count(is_extreme, 1);
  if (extreme > 0 && static_cast<std::ptrdiff_t>(matches.size()) - extreme >= 4) {
    matches = keep(matches, is_extreme, 0);
    if (const std::optional<Homography> refined = estimator_->estimate(points_of(matches), random)) {
      matches = keep(matches, refined->is_inlier, 1);
      homography = refined->matrix;
    }
    if (matches.empty()) return result;
  }
  result.link = {.i = pair.i, .j = pair.j, .matches = std::move(matches), .homography = homography};
  result.is_accepted = true;
  return result;
}

std::vector<ImagePair> ImageMatcher::close_loops(std::vector<Verified> verified, int image_count, MessageLog& log) {
  constexpr int min_links = 4;  // between two images that a weak pair may connect
  std::vector<std::vector<int>> neighbors(static_cast<std::size_t>(image_count));
  for (const Verified& pair : verified) {
    if (pair.is_weak) continue;
    neighbors[static_cast<std::size_t>(pair.link.i)].push_back(pair.link.j);
    neighbors[static_cast<std::size_t>(pair.link.j)].push_back(pair.link.i);
  }
  const auto count_links = [&](int from, int to) {  // -1: not connected
    std::vector<int> distance(neighbors.size(), -1);
    std::queue<int> waiting{{from}};
    distance[static_cast<std::size_t>(from)] = 0;
    while (!waiting.empty()) {
      const auto at = static_cast<std::size_t>(waiting.front());
      waiting.pop();
      for (const int next : neighbors[at]) {
        if (distance[static_cast<std::size_t>(next)] >= 0) continue;
        distance[static_cast<std::size_t>(next)] = distance[at] + 1;
        waiting.push(next);
      }
    }
    return distance[static_cast<std::size_t>(to)];
  };
  std::vector<ImagePair> links;
  for (Verified& pair : verified) {
    if (pair.is_weak) {
      if (count_links(pair.link.i, pair.link.j) < min_links) continue;
      log.add("Image matching | Loop closure: kept weak pair {}-{} ({} inliers)\n", pair.link.i + 1, pair.link.j + 1,
              pair.link.matches.size());
    }
    links.push_back(std::move(pair.link));
  }
  return links;
}

std::vector<int> ImageMatcher::connected_components(const std::vector<ImagePair>& links, int image_count) {
  std::vector<int> parent(static_cast<std::size_t>(image_count));
  std::iota(parent.begin(), parent.end(), 0);
  const auto root = [&](int image) {
    while (parent[static_cast<std::size_t>(image)] != image) image = parent[static_cast<std::size_t>(image)];
    return image;
  };
  for (const ImagePair& link : links) {
    const int a = root(link.i);
    const int b = root(link.j);
    parent[static_cast<std::size_t>(std::max(a, b))] = std::min(a, b);
  }
  // Numbered in the order of their first images
  std::vector<int> number(parent.size(), -1);
  std::vector<int> components;
  int next = 0;
  for (int image = 0; image < image_count; ++image) {
    int& found = number[static_cast<std::size_t>(root(image))];
    if (found < 0) found = next++;
    components.push_back(found);
  }
  return components;
}

}  // namespace autopanostitch

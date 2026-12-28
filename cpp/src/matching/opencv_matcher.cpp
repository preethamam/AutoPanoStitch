#include "matching/opencv_matcher.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <opencv2/features2d.hpp>
#include <opencv2/flann/miniflann.hpp>
#include <utility>

#include "utils/random_stream.h"

#ifdef AUTOPANOSTITCH_HAS_CUDA
#include "cuda/cuda_neighbors.h"
#endif

namespace autopanostitch {
namespace {

/// Nearest features found by OpenCV: squared Euclidean distances, or Hamming distances.
class OpenCvSearch {
 public:
  /// Prepares the search among some descriptors.
  /// @param descriptors One descriptor per row.
  /// @param is_exhaustive true: compare all of them; false: use an index of FLANN.
  OpenCvSearch(cv::Mat descriptors, bool is_exhaustive) : descriptors_{std::move(descriptors)} {
    const bool is_binary = descriptors_.depth() == CV_8U;
    if (is_exhaustive) {
      matcher_ = cv::BFMatcher::create(is_binary ? cv::NORM_HAMMING : cv::NORM_L2SQR);
      // In blocks that fit into the cache; otherwise all threads wait for the memory
      std::vector<cv::Mat> blocks;
      for (int first = 0; first < descriptors_.rows; first += block)
        blocks.push_back(descriptors_.rowRange(first, std::min(first + block, descriptors_.rows)));
      matcher_->add(blocks);
    } else if (is_binary) {
      index_.build(descriptors_, cv::flann::HierarchicalClusteringIndexParams(), cvflann::FLANN_DIST_HAMMING);
    } else {
      index_.build(descriptors_, cv::flann::KDTreeIndexParams(), cvflann::FLANN_DIST_L2);
    }
  }

  /// One or two neighbors of each query; -1 and infinite if there is none.
  /// @param queries One descriptor per row.
  /// @param neighbors 1 or 2.
  /// @return Index of the nearest descriptor and the distances, for each query.
  [[nodiscard]] ExactSearch::Pair nearest(const cv::Mat& queries, int neighbors) {
    ExactSearch::Pair result;
    const auto count = static_cast<std::size_t>(queries.rows);
    result.partner.assign(count, -1);
    result.nearest.assign(count, std::numeric_limits<float>::infinity());
    result.second = result.nearest;
    if (count == 0) return result;
    neighbors = std::min(neighbors, descriptors_.rows);
    const auto keep = [&](std::size_t query, int rank, int found, float distance) {
      if (found < 0 || found >= descriptors_.rows) return;
      if (rank == 0) {
        result.partner[query] = found;
        result.nearest[query] = distance;
      } else {
        result.second[query] = distance;
      }
    };
    if (matcher_) {
      std::vector<std::vector<cv::DMatch>> matches;
      matcher_->knnMatch(queries, matches, neighbors);
      for (std::size_t query = 0; query < matches.size(); ++query)
        for (std::size_t rank = 0; rank < matches[query].size(); ++rank)
          keep(query, static_cast<int>(rank), matches[query][rank].imgIdx * block + matches[query][rank].trainIdx,
               matches[query][rank].distance);
      return result;
    }
    cv::Mat found(queries.rows, neighbors, CV_32S, cv::Scalar(-1));
    cv::Mat distance(queries.rows, neighbors, queries.depth() == CV_8U ? CV_32S : CV_32F, cv::Scalar(0));
    index_.knnSearch(queries, found, distance, neighbors, cv::flann::SearchParams());
    distance.convertTo(distance, CV_32F);
    for (int row = 0; row < queries.rows; ++row)
      for (int rank = 0; rank < neighbors; ++rank)
        keep(static_cast<std::size_t>(row), rank, found.at<int>(row, rank), distance.at<float>(row, rank));
    return result;
  }

 private:
  static constexpr int block = 512;

  cv::Mat descriptors_;
  cv::Ptr<cv::BFMatcher> matcher_;
  cv::flann::Index index_;
};

}  // namespace

OpenCvMatcher::OpenCvMatcher(const MatchingSettings& settings, int seed, const DevicePool& devices)
    : PairwiseMatcher{settings, seed}, use_gpu_{settings.use_gpu}, devices_{devices} {}

float OpenCvMatcher::limit(const DescriptorPool& pool) const noexcept {
  if (pool.is_binary()) return static_cast<float>(std::round(8 * pool.length() * threshold_ / 100));
  return static_cast<float>(4 * threshold_ / 100);  // squared distances of unit vectors reach 4
}

std::vector<ImagePair> OpenCvMatcher::match(const std::vector<Image>& images) const {
#ifdef AUTOPANOSTITCH_HAS_CUDA
  if (use_gpu_ && !devices_.empty()) {
    const DescriptorPool pool{images};
    std::vector<ImagePair> pairs = ImagePair::all(static_cast<int>(images.size()));
    std::vector<std::pair<int, int>> numbers;
    for (const ImagePair& pair : pairs) numbers.emplace_back(pair.i, pair.j);
    if (const auto results = CudaNeighbors::compare(pool, numbers, devices_)) {
      for (std::size_t p = 0; p < pairs.size(); ++p)
        pairs[p].matches = mutual_matches((*results)[p].found, (*results)[p].best_of_second, limit(pool), max_ratio_);
      return pairs;
    }
  }
#endif
  return PairwiseMatcher::match(images);
}

std::vector<Match> OpenCvMatcher::match_pair(const DescriptorPool& pool, int i, int j) const {
  // OpenCV has no read-only matrix; the search does not change the data
  const auto descriptors = [&](int image) {
    const int first = pool.first(image);
    return pool.is_binary()
               ? cv::Mat(pool.count(image), pool.length(), CV_8U, const_cast<std::uint8_t*>(pool.bits(first)))
               : cv::Mat(pool.count(image), pool.length(), CV_32F, const_cast<float*>(pool.numbers(first)));
  };
  const cv::Mat first = descriptors(i);
  const cv::Mat second = descriptors(j);
  // FLANN takes its random numbers from here; every thread has its own state, and 0 is not allowed
  cv::theRNG().state = 1 + static_cast<std::uint64_t>(RandomStream::for_pair(seed_, i, j).below(1 << 30));
  const ExactSearch::Pair found = OpenCvSearch{second, is_exhaustive_}.nearest(first, 2);

  // The other direction, only for the features with a clear match
  std::vector<int> wanted;
  for (std::size_t k = 0; k < found.partner.size(); ++k)
    if (is_clear(found, k, limit(pool), max_ratio_)) wanted.push_back(found.partner[k]);
  if (wanted.empty()) return {};
  std::ranges::sort(wanted);
  wanted.erase(std::ranges::unique(wanted).begin(), wanted.end());
  cv::Mat queries(static_cast<int>(wanted.size()), second.cols, second.type());
  for (std::size_t k = 0; k < wanted.size(); ++k) second.row(wanted[k]).copyTo(queries.row(static_cast<int>(k)));
  const ExactSearch::Pair back = OpenCvSearch{first, is_exhaustive_}.nearest(queries, 1);
  std::vector<int> best_of_second(static_cast<std::size_t>(second.rows), -1);
  for (std::size_t k = 0; k < wanted.size(); ++k) best_of_second[static_cast<std::size_t>(wanted[k])] = back.partner[k];
  return mutual_matches(found, best_of_second, limit(pool), max_ratio_);
}

}  // namespace autopanostitch

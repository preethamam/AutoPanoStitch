#include "matching/flann_search.h"

#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>

#include <algorithm>
#include <limits>
#include <opencv2/flann/miniflann.hpp>

namespace autopanostitch {

Neighbors FlannSearch::search(const DescriptorPool& pool, int k, int seed) {
  const int count = pool.count();
  Neighbors result{.k = k};
  result.index.assign(static_cast<std::size_t>(count) * static_cast<std::size_t>(k), -1);
  result.distance.assign(result.index.size(), std::numeric_limits<float>::infinity());

  // The trees of a few descriptors can end before they have found enough neighbors, and comparing
  // everything takes no time
  constexpr int small_pool = 1000;
  const int wanted = std::min(k, count);  // FLANN cannot return more
  if (wanted == 0) return result;

  // OpenCV has no read-only matrix; the search does not change the data
  const cv::Mat all = pool.is_binary() ? cv::Mat(count, pool.length(), CV_8U, const_cast<std::uint8_t*>(pool.bits(0)))
                                       : cv::Mat(count, pool.length(), CV_32F, const_cast<float*>(pool.numbers(0)));
  // The trees of borderline sets decide which images are linked. With this start value and seed 0
  // the test sets come out as in most runs of the MATLAB version
  constexpr std::uint64_t start = 16;
  cv::theRNG().state = start + static_cast<std::uint64_t>(seed);
  cv::flann::Index index;
  if (pool.is_binary()) {
    index.build(all, cv::flann::LshIndexParams(12, 20, 2), cvflann::FLANN_DIST_HAMMING);
  } else if (count <= small_pool) {
    index.build(all, cv::flann::LinearIndexParams(), cvflann::FLANN_DIST_L2);
  } else {
    index.build(all, cv::flann::KDTreeIndexParams(4), cvflann::FLANN_DIST_L2);
  }

  tbb::parallel_for(tbb::blocked_range<int>(0, count, 256), [&](const tbb::blocked_range<int>& part) {
    const int rows = static_cast<int>(part.size());
    const cv::Mat queries = all.rowRange(part.begin(), part.end());
    cv::Mat found(rows, wanted, CV_32S);
    cv::Mat distance(rows, wanted, pool.is_binary() ? CV_32S : CV_32F, cv::Scalar(-1));
    index.knnSearch(queries, found, distance, wanted, cv::flann::SearchParams(32));
    if (pool.is_binary()) distance.convertTo(distance, CV_32F);
    for (int row = 0; row < rows; ++row) {
      const std::ptrdiff_t first = (static_cast<std::ptrdiff_t>(part.begin()) + row) * k;
      std::copy_n(found.ptr<int>(row), wanted, result.index.begin() + first);
      std::copy_n(distance.ptr<float>(row), wanted, result.distance.begin() + first);
    }
  });
  // Hashing can find fewer than k neighbors
  for (int& at : result.index)
    if (at < 0 || at >= count) at = -1;
  return result;
}

}  // namespace autopanostitch

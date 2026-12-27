#include "features/opencv_detectors.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <opencv2/imgproc.hpp>
#include <opencv2/xfeatures2d.hpp>
#include <opencv2/xfeatures2d/nonfree.hpp>
#include <utility>

namespace autopanostitch {
namespace {

constexpr double min_contrast = 51;  // 0.2 of the largest gray value

}  // namespace

// ---- Common parts ----

Features OpenCvDetector::extract_gray(const Raster& gray) const {
  // OpenCV does not change the image, but has no matrix type for constant data
  const cv::Mat view{gray.height(), gray.width(), CV_8UC1, const_cast<std::uint8_t*>(gray.row(0)), gray.stride()};
  const Found found = find(view);
  Features features;
  if (found.descriptors.empty()) return features;

  features.keypoints.reserve(found.keypoints.size());
  for (const cv::KeyPoint& keypoint : found.keypoints) features.keypoints.push_back({keypoint.pt.x, keypoint.pt.y});

  Descriptors& descriptors = features.descriptors;
  descriptors.length = found.descriptors.cols;
  descriptors.is_binary = found.descriptors.type() == CV_8U;
  for (int k = 0; k < found.descriptors.rows; ++k) {
    if (descriptors.is_binary) {
      const auto* row = found.descriptors.ptr<std::uint8_t>(k);
      descriptors.bits.insert(descriptors.bits.end(), row, row + descriptors.length);
    } else {
      const auto* row = found.descriptors.ptr<float>(k);
      descriptors.numbers.insert(descriptors.numbers.end(), row, row + descriptors.length);
    }
  }
  return features;
}

OpenCvDetector::Found OpenCvDetector::describe_with_freak(const cv::Mat& gray, std::vector<cv::KeyPoint> keypoints) {
  Found found{std::move(keypoints), {}};
  if (!found.keypoints.empty())
    cv::xfeatures2d::FREAK::create(true, true, 7.0F, 4)->compute(gray, found.keypoints, found.descriptors);
  return found;
}

void OpenCvDetector::drop_weak(std::vector<cv::KeyPoint>& keypoints) {
  float strongest = 0;
  for (const cv::KeyPoint& keypoint : keypoints) strongest = std::max(strongest, keypoint.response);
  std::erase_if(keypoints,
                [limit = 0.1F * strongest](const cv::KeyPoint& keypoint) { return keypoint.response < limit; });
}

int OpenCvDetector::octaves_for(const cv::Mat& gray, int wanted) {
  return std::min(wanted, static_cast<int>(std::floor(std::log2(std::min(gray.rows, gray.cols)))));
}

// ---- Detectors ----

SiftDetector::SiftDetector(const FeaturesSettings& settings)
    : layers_{settings.layers_in_octave},
      contrast_threshold_{settings.contrast_threshold * settings.layers_in_octave},  // OpenCV divides by the layers
      edge_threshold_{settings.edge_threshold},
      sigma_{settings.sigma} {}

OpenCvDetector::Found SiftDetector::find(const cv::Mat& gray) const {
  Found found;
  // The precise upscaling, as in MATLAB: without it all positions are 0.25 pixels off
  cv::SIFT::create(0, layers_, contrast_threshold_, edge_threshold_, sigma_, CV_32F, true)
      ->detectAndCompute(gray, cv::noArray(), found.keypoints, found.descriptors);
  return found;
}

cv::Mat1f HarrisDetector::strength(const cv::Mat& gray) {
  const int h = gray.rows;
  const int w = gray.cols;
  cv::Mat3f products(h, w);  // xx, yy, xy of the gradient
  for (int y = 0; y < h; ++y) {
    // The gradient of the border is that of the next inner pixel
    const int row = std::clamp(y, 1, h - 2);
    const auto* above = gray.ptr<std::uint8_t>(row - 1);
    const auto* at = gray.ptr<std::uint8_t>(row);
    const auto* below = gray.ptr<std::uint8_t>(row + 1);
    for (int x = 0; x < w; ++x) {
      const int col = std::clamp(x, 1, w - 2);
      const float dx = static_cast<float>(at[col + 1] - at[col - 1]) / 255.0F;
      const float dy = static_cast<float>(below[col] - above[col]) / 255.0F;
      products(y, x) = {dx * dx, dy * dy, dx * dy};
    }
  }
  cv::GaussianBlur(products, products, {5, 5}, 5.0 / 3, 5.0 / 3, cv::BORDER_REPLICATE);

  cv::Mat1f result(h, w);
  for (int y = 0; y < h; ++y)
    for (int x = 0; x < w; ++x) {
      const cv::Vec3f& p = products(y, x);
      const float trace = p[0] + p[1];
      result(y, x) = p[0] * p[1] - p[2] * p[2] - 0.04F * trace * trace;
    }
  return result;
}

OpenCvDetector::Found HarrisDetector::find(const cv::Mat& gray) const {
  if (gray.rows < 3 || gray.cols < 3) return {};
  const cv::Mat1f metric = strength(gray);
  double strongest = 0;
  cv::minMaxLoc(metric, nullptr, &strongest);
  if (strongest <= 0) return {};
  const auto limit = static_cast<float>(0.01 * strongest);
  std::vector<cv::KeyPoint> corners;

  for (int x = 1; x + 1 < metric.cols; ++x)  // column by column, as MATLAB lists them
    for (int y = 1; y + 1 < metric.rows; ++y) {
      const float center = metric(y, x);
      if (center < limit) continue;
      const cv::Matx33f m = metric(cv::Rect{x - 1, y - 1, 3, 3});
      if (std::ranges::any_of(m.val, [center](float value) { return value > center; })) continue;

      // Peak of a parabolic surface fitted to the nine values
      const float left = m(0, 0) + m(1, 0) + m(2, 0);
      const float right = m(0, 2) + m(1, 2) + m(2, 2);
      const float top = m(0, 0) + m(0, 1) + m(0, 2);
      const float bottom = m(2, 0) + m(2, 1) + m(2, 2);
      const float xx = (left + right - 2 * (m(0, 1) + center + m(2, 1))) / 3;
      const float yy = (top + bottom - 2 * (m(1, 0) + center + m(1, 2))) / 3;
      const float xy = (m(0, 0) + m(2, 2) - m(0, 2) - m(2, 0)) / 4;
      const float gx = (right - left) / 6;
      const float gy = (bottom - top) / 6;
      const float determinant = xx * yy - xy * xy;
      float dx = determinant == 0 ? 0 : (xy * gy - yy * gx) / determinant;
      float dy = determinant == 0 ? 0 : (xy * gx - xx * gy) / determinant;
      if (!(std::abs(dx) < 1 && std::abs(dy) < 1)) dx = dy = 0;
      corners.emplace_back(static_cast<float>(x) + dx, static_cast<float>(y) + dy, corner_size, -1.0F, center);
    }
  return describe_with_freak(gray, std::move(corners));
}

OpenCvDetector::Found FastDetector::find(const cv::Mat& gray) const {
  std::vector<cv::KeyPoint> corners;
  cv::FAST(gray, corners, static_cast<int>(min_contrast), true);
  drop_weak(corners);
  for (cv::KeyPoint& corner : corners) corner.size = corner_size;
  return describe_with_freak(gray, std::move(corners));
}

OpenCvDetector::Found SurfDetector::find(const cv::Mat& gray) const {
  Found found;
  cv::xfeatures2d::SURF::create(1000, 8, 2, false, false)
      ->detectAndCompute(gray, cv::noArray(), found.keypoints, found.descriptors);
  return found;
}

OpenCvDetector::Found BriskDetector::find(const cv::Mat& gray) const {
  std::vector<cv::KeyPoint> points;
  cv::BRISK::create(static_cast<int>(min_contrast), octaves_for(gray, 4))->detect(gray, points);
  drop_weak(points);
  for (cv::KeyPoint& point : points) point.size *= 1.5F;  // from the BRISK to the FREAK pattern
  return describe_with_freak(gray, std::move(points));
}

OpenCvDetector::Found OrbDetector::find(const cv::Mat& gray) const {
  constexpr int patch = 31;
  const double fitting = std::floor(std::log(std::min(gray.rows, gray.cols) / (2.0 * patch + 1)) / std::log(1.2)) + 1;
  if (fitting < 1) return {};
  Found found;
  cv::ORB::create(gray.rows * gray.cols, 1.2F, std::min(8, static_cast<int>(fitting)), patch, 0, 2,
                  cv::ORB::HARRIS_SCORE, patch, 20)
      ->detectAndCompute(gray, cv::noArray(), found.keypoints, found.descriptors);
  return found;
}

OpenCvDetector::Found KazeDetector::find(const cv::Mat& gray) const {
  Found found;
  const int octaves = octaves_for(gray, 3);
  if (octaves < 1) return found;
  // Two steps, as in MATLAB: OpenCV gives other descriptors when it does both at once
  const auto kaze = cv::KAZE::create(false, false, 0.0001F, octaves, 4, cv::KAZE::DIFF_PM_G2);
  kaze->detect(gray, found.keypoints);
  kaze->compute(gray, found.keypoints, found.descriptors);
  return found;
}

}  // namespace autopanostitch

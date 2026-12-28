#pragma once

#include <opencv2/core.hpp>
#include <opencv2/features2d.hpp>
#include <vector>

#include "autopanostitch/feature_detector.h"

namespace autopanostitch {

/// Base class of the detectors of OpenCV. Their parameters are those that the MATLAB
/// detectors pass to OpenCV. A new OpenCV object is made for every image, because these
/// objects must not be shared between threads.
class OpenCvDetector : public FeatureDetector {
 protected:
  /// Pairs of keypoints and descriptors in the order of OpenCV.
  struct Found {
    std::vector<cv::KeyPoint> keypoints;
    cv::Mat descriptors;
  };

  [[nodiscard]] Features extract_gray(const Raster& gray) const final;
  /// Keypoints and descriptors of a grayscale image.
  /// @param gray Grayscale image.
  /// @return One row of descriptors per keypoint.
  [[nodiscard]] virtual Found find(const cv::Mat& gray) const = 0;

  /// FREAK descriptors, which MATLAB uses for corners and BRISK points.
  /// @param gray Grayscale image.
  /// @param keypoints Keypoints with their size in pixels.
  /// @return The keypoints that got a descriptor.
  [[nodiscard]] static Found describe_with_freak(const cv::Mat& gray, std::vector<cv::KeyPoint> keypoints);

  /// Drop keypoints with less than 10% of the strongest response.
  /// @param keypoints Keypoints with their response; changed.
  static void drop_weak(std::vector<cv::KeyPoint>& keypoints);

  /// Number of octaves that fit into the image, at most `wanted`.
  /// @param gray Grayscale image.
  /// @param wanted Largest number.
  /// @return Number of octaves.
  [[nodiscard]] static int octaves_for(const cv::Mat& gray, int wanted);

  /// Diameter of the FREAK pattern for corners, which have no scale.
  static constexpr float corner_size = 18;
};

/// SIFT with the settings of the user.
class SiftDetector final : public OpenCvDetector {
 public:
  /// Takes the four values of SIFT from the settings.
  /// @param settings Settings of the user; the needed values are copied.
  explicit SiftDetector(const FeaturesSettings& settings);

 protected:
  [[nodiscard]] Found find(const cv::Mat& gray) const override;

 private:
  int layers_;
  double contrast_threshold_;
  double edge_threshold_;
  double sigma_;
};

/// Harris corners found by own code that follows MATLAB, with FREAK descriptors.
class HarrisDetector final : public OpenCvDetector {
 protected:
  [[nodiscard]] Found find(const cv::Mat& gray) const override;

 private:
  /// Corner strength of every pixel.
  /// @param gray Grayscale image.
  /// @return One value per pixel.
  [[nodiscard]] static cv::Mat1f strength(const cv::Mat& gray);
};

/// FAST corners with FREAK descriptors.
class FastDetector final : public OpenCvDetector {
 protected:
  [[nodiscard]] Found find(const cv::Mat& gray) const override;
};

/// SURF with its own descriptors.
class SurfDetector final : public OpenCvDetector {
 protected:
  [[nodiscard]] Found find(const cv::Mat& gray) const override;
};

/// BRISK points with FREAK descriptors.
class BriskDetector final : public OpenCvDetector {
 protected:
  [[nodiscard]] Found find(const cv::Mat& gray) const override;
};

/// ORB with its own descriptors.
class OrbDetector final : public OpenCvDetector {
 protected:
  [[nodiscard]] Found find(const cv::Mat& gray) const override;
};

/// KAZE with its own descriptors.
class KazeDetector final : public OpenCvDetector {
 protected:
  [[nodiscard]] Found find(const cv::Mat& gray) const override;
};

}  // namespace autopanostitch

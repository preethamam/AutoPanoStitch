#pragma once

#include <memory>

#include "autopanostitch/image.h"
#include "autopanostitch/settings.h"

namespace autopanostitch {

/// Finds keypoints and their descriptors in an image. Several threads can use one object.
class FeatureDetector {
 public:
  virtual ~FeatureDetector() = default;
  FeatureDetector(const FeatureDetector&) = delete;
  FeatureDetector(FeatureDetector&&) = delete;
  FeatureDetector& operator=(const FeatureDetector&) = delete;
  FeatureDetector& operator=(FeatureDetector&&) = delete;

  /// Features of an RGB or grayscale image.
  /// @param image RGB or grayscale image.
  /// @return Keypoints in pixels of this image, with one descriptor each.
  [[nodiscard]] Features extract(const Raster& image) const;

  /// Detector chosen by the setting features.detector.
  /// @param settings Name of the detector and the values of SIFT.
  /// @return A new detector.
  [[nodiscard]] static std::unique_ptr<FeatureDetector> create(const FeaturesSettings& settings);

 protected:
  FeatureDetector() = default;

  /// Features of a grayscale image of at least one pixel.
  /// @param gray Image with one channel.
  /// @return Keypoints with one descriptor each.
  [[nodiscard]] virtual Features extract_gray(const Raster& gray) const = 0;
};

}  // namespace autopanostitch

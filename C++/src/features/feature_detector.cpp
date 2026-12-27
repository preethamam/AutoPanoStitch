#include "autopanostitch/feature_detector.h"

#include <stdexcept>

#include "features/opencv_detectors.h"

namespace autopanostitch {

Features FeatureDetector::extract(const Raster& image) const {
  return image.empty() ? Features{} : extract_gray(image.gray());
}

std::unique_ptr<FeatureDetector> FeatureDetector::create(const FeaturesSettings& settings) {
  const std::string& name = settings.detector;
  if (name == "SIFT") return std::make_unique<SiftDetector>(settings);
  if (name == "HARRIS") return std::make_unique<HarrisDetector>();
  if (name == "FAST") return std::make_unique<FastDetector>();
  if (name == "SURF") return std::make_unique<SurfDetector>();
  if (name == "BRISK") return std::make_unique<BriskDetector>();
  if (name == "ORB") return std::make_unique<OrbDetector>();
  if (name == "KAZE") return std::make_unique<KazeDetector>();
  throw std::logic_error("No class for the detector " + name);
}

}  // namespace autopanostitch

#pragma once

#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "autopanostitch/bundle_adjuster.h"

namespace autopanostitch {

/// Estimates one focal length for all images from the homographies between them.
class FocalEstimator {
 public:
  virtual ~FocalEstimator() = default;
  FocalEstimator(const FocalEstimator&) = delete;
  FocalEstimator(FocalEstimator&&) = delete;
  FocalEstimator& operator=(const FocalEstimator&) = delete;
  FocalEstimator& operator=(FocalEstimator&&) = delete;

  /// Focal length in pixels, or nothing if the homographies do not tell it.
  [[nodiscard]] virtual std::optional<double> estimate(const std::vector<LinkedPoints>& links,
                                                       const std::vector<ImageSize>& sizes) const = 0;
  /// Text for the messages.
  [[nodiscard]] virtual const char* label() const = 0;

  /// Estimator chosen by the setting adjustment.focalMethod.
  [[nodiscard]] static std::unique_ptr<FocalEstimator> create(const std::string& name);

  /// Homography between image coordinates that start in the image centers.
  [[nodiscard]] static Matrix3 centered(const Matrix3& homography, ImageSize to, ImageSize from);

 protected:
  FocalEstimator() = default;

  /// Homography of a link, centered and with the determinant 1; not finite if it is singular.
  [[nodiscard]] static Matrix3 normalized(const LinkedPoints& link, const std::vector<ImageSize>& sizes);
};

/// Method of Shum and Szeliski, "Construction of Panoramic Image Mosaics with Global and
/// Local Alignment" (2001): a focal length from each homography, and their median.
class ShumSzeliskiFocal final : public FocalEstimator {
 public:
  [[nodiscard]] std::optional<double> estimate(const std::vector<LinkedPoints>& links,
                                               const std::vector<ImageSize>& sizes) const override;
  [[nodiscard]] const char* label() const override {
    return "Estimated focal length Shum–Szeliski (single homography H)";
  }

 private:
  [[nodiscard]] static double from_homography(const Matrix3& h);
  /// Focal length from two equations for its square, NaN if both fail.
  [[nodiscard]] static double combine(double value1, double weight1, double value2, double weight2);
};

/// Two constraints per homography on the image of the absolute conic, without outliers.
class ConstraintFocal final : public FocalEstimator {
 public:
  [[nodiscard]] std::optional<double> estimate(const std::vector<LinkedPoints>& links,
                                               const std::vector<ImageSize>& sizes) const override;
  [[nodiscard]] const char* label() const override { return "Estimated focal length (robust)"; }
};

}  // namespace autopanostitch

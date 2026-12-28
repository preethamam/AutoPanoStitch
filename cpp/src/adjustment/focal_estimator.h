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
  /// @param links Matched points and homographies of all linked pairs.
  /// @param sizes Size of each image.
  /// @return Focal length in pixels.
  [[nodiscard]] virtual std::optional<double> estimate(const std::vector<LinkedPoints>& links,
                                                       const std::vector<ImageSize>& sizes) const = 0;
  /// @return Text for the messages.
  [[nodiscard]] virtual const char* label() const = 0;

  /// Estimator chosen by the setting adjustment.focalMethod.
  /// @param name "shumSzeliskiOneHPaper" or "wConstraint".
  /// @return A new estimator.
  [[nodiscard]] static std::unique_ptr<FocalEstimator> create(const std::string& name);

  /// Homography between image coordinates that start in the image centers.
  /// @param homography Homography between pixels.
  /// @param to Size of the target image.
  /// @param from Size of the source image.
  /// @return The homography between centered coordinates.
  [[nodiscard]] static Matrix3 centered(const Matrix3& homography, ImageSize to, ImageSize from);

 protected:
  FocalEstimator() = default;

  /// Homography of a link, centered and with the determinant 1; not finite if it is singular.
  /// @param link Linked pair with its homography.
  /// @param sizes Size of each image.
  /// @return The scaled homography.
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
  /// Focal length from one centered homography, NaN if it does not tell it.
  /// @param h Centered homography.
  /// @return Focal length in pixels.
  [[nodiscard]] static double from_homography(const Matrix3& h);
  /// Focal length from two equations for its square, NaN if both fail.
  /// @param value1 Square of the focal length from the first equation.
  /// @param weight1 Denominator of the first equation; a large one is reliable.
  /// @param value2 Square of the focal length from the second equation.
  /// @param weight2 Denominator of the second equation.
  /// @return Focal length in pixels.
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

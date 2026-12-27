#pragma once

#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "autopanostitch/matrix.h"

namespace autopanostitch {

/// How the image of a flat scene can change from one picture to the next.
class MotionModel {
 public:
  /// Directions in which the homographies change, with their expected size.
  struct Basis {
    std::vector<Matrix3> directions;
    std::vector<double> sigma;
  };

  virtual ~MotionModel() = default;
  MotionModel(const MotionModel&) = delete;
  MotionModel(MotionModel&&) = delete;
  MotionModel& operator=(const MotionModel&) = delete;
  MotionModel& operator=(MotionModel&&) = delete;

  /// Name for the messages.
  [[nodiscard]] virtual const char* name() const = 0;
  /// Name in the setting panorama.cameraMotion.
  [[nodiscard]] virtual const char* setting() const = 0;
  /// One entry per parameter; `sigma` is the expected change of the numbers without unit and
  /// `size` a typical image size in pixels.
  [[nodiscard]] virtual Basis basis(double sigma, double size) const = 0;
  /// Least-squares fit from the points `from` to the points `to`; nothing if the measured
  /// homographies of the pairs already belong to the model.
  [[nodiscard]] virtual std::optional<Matrix3> fit(const Eigen::Matrix2Xd& from, const Eigen::Matrix2Xd& to) const = 0;

  /// The model of a setting and all simpler ones, simplest last. The pure translation is only
  /// included with `with_translation`, or if it is the motion itself.
  [[nodiscard]] static std::vector<std::unique_ptr<MotionModel>> simpler_than(const std::string& motion,
                                                                              bool with_translation);

 protected:
  MotionModel() = default;

  [[nodiscard]] static Matrix3 unit(int row, int column);
};

/// Shift.
class TranslationMotion final : public MotionModel {
 public:
  [[nodiscard]] const char* name() const override { return "translation"; }
  [[nodiscard]] const char* setting() const override { return "translation"; }
  [[nodiscard]] Basis basis(double sigma, double size) const override;
  [[nodiscard]] std::optional<Matrix3> fit(const Eigen::Matrix2Xd& from, const Eigen::Matrix2Xd& to) const override;
};

/// Shift, rotation and scale.
class SimilarityMotion final : public MotionModel {
 public:
  [[nodiscard]] const char* name() const override { return "similarity"; }
  [[nodiscard]] const char* setting() const override { return "planar"; }
  [[nodiscard]] Basis basis(double sigma, double size) const override;
  [[nodiscard]] std::optional<Matrix3> fit(const Eigen::Matrix2Xd& from, const Eigen::Matrix2Xd& to) const override;
};

/// Similarity and skew.
class AffineMotion final : public MotionModel {
 public:
  [[nodiscard]] const char* name() const override { return "affine"; }
  [[nodiscard]] const char* setting() const override { return "planarSkew"; }
  [[nodiscard]] Basis basis(double sigma, double size) const override;
  [[nodiscard]] std::optional<Matrix3> fit(const Eigen::Matrix2Xd& from, const Eigen::Matrix2Xd& to) const override;
};

/// Any homography.
class ProjectiveMotion final : public MotionModel {
 public:
  [[nodiscard]] const char* name() const override { return "projective"; }
  [[nodiscard]] const char* setting() const override { return "planarPerspective"; }
  [[nodiscard]] Basis basis(double sigma, double size) const override;
  [[nodiscard]] std::optional<Matrix3> fit(const Eigen::Matrix2Xd&, const Eigen::Matrix2Xd&) const override {
    return std::nullopt;
  }
};

}  // namespace autopanostitch

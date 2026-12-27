#pragma once

#include "autopanostitch/projection.h"

namespace autopanostitch {

/// Round projections: the distance from the center depends only on the angle to the view.
class DiskProjection : public Projection {
 public:
  [[nodiscard]] Vector2 to_surface(const Vector3& ray) const override;
  void fill_rays(std::span<const double> a, std::span<const double> b, RayTable& rays) const override;

 protected:
  /// `radius` is the distance from the center that shows everything the projection can show.
  DiskProjection(std::string name, double radius) : Projection{std::move(name), false, false}, radius_{radius} {}

  /// Distance from the center for the parts of a ray across and along the view, NaN if hidden.
  [[nodiscard]] virtual double distance(double across, double along) const = 0;
  /// Depth of the ray at a distance from the center.
  [[nodiscard]] virtual double depth(double distance) const = 0;

  [[nodiscard]] Layout arrange(const CameraRig& rig, int reference, const RenderOptions& options,
                               MessageLog& log) const override;

  double radius_;
};

/// The distance is the angle to the view direction (equidistant).
class Fisheye final : public DiskProjection {
 public:
  Fisheye();

 protected:
  [[nodiscard]] double distance(double across, double along) const override;
  [[nodiscard]] double depth(double distance) const override;
};

/// A globe seen from far away.
class Orthographic final : public DiskProjection {
 public:
  Orthographic() : DiskProjection{"orthographic", 1} {}

 protected:
  [[nodiscard]] double distance(double across, double along) const override;
  [[nodiscard]] double depth(double distance) const override;
};

}  // namespace autopanostitch

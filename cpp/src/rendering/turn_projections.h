#pragma once

#include "autopanostitch/projection.h"
#include "rendering/camera_rig.h"

namespace autopanostitch {

/// Projections onto a surface around an axis, which can show a full turn.
class TurnProjection : public Projection {
 protected:
  /// `name` starts with a capital letter, because "transverse" can stand before it.
  /// @param name Name with a capital letter.
  /// @param is_transverse Whether the axis is horizontal.
  TurnProjection(const std::string& name, bool is_transverse);

  /// Azimuth range and the range of the second surface coordinate.
  /// @param rig Cameras, turned so that the cut lies in a gap.
  /// @param log Gets the warnings about hidden parts.
  /// @return Ranges in the units of to_surface().
  [[nodiscard]] virtual CameraRig::Bounds turn_bounds(const CameraRig& rig, MessageLog& log) const = 0;
  /// Cut a range at the largest useful coordinate, with a warning.
  /// @param bounds Range to cut; changed.
  /// @param largest Largest useful coordinate.
  /// @param degrees The same limit as an angle, for the warning.
  /// @param log Gets the warning.
  void limit_range(CameraRig::Bounds& bounds, double largest, int degrees, MessageLog& log) const;

  [[nodiscard]] Layout arrange(const CameraRig& rig, int reference, const RenderOptions& options,
                               MessageLog& log) const override;
};

/// Cylinder: vertical lines stay straight, and the height grows with the tangent of the elevation.
class Cylindrical final : public TurnProjection {
 public:
  /// With `is_transverse` the axis is horizontal; the same holds for the classes below.
  /// @param is_transverse Whether the axis is horizontal.
  explicit Cylindrical(bool is_transverse) : TurnProjection{"Cylindrical", is_transverse} {}
  [[nodiscard]] Vector2 to_surface(const Vector3& ray) const override;
  void fill_rays(std::span<const double> a, std::span<const double> b, RayTable& rays) const override;

 protected:
  [[nodiscard]] CameraRig::Bounds turn_bounds(const CameraRig& rig, MessageLog& log) const override;
};

/// Sphere: both coordinates are angles, so that it can show everything.
class Spherical final : public TurnProjection {
 public:
  /// Sphere with a vertical or horizontal axis.
  /// @param is_transverse Whether the axis is horizontal.
  explicit Spherical(bool is_transverse) : TurnProjection{"Spherical", is_transverse} {}
  [[nodiscard]] Vector2 to_surface(const Vector3& ray) const override;
  void fill_rays(std::span<const double> a, std::span<const double> b, RayTable& rays) const override;

 protected:
  [[nodiscard]] CameraRig::Bounds turn_bounds(const CameraRig& rig, MessageLog& log) const override;
};

/// Mercator: a sphere stretched toward the poles, so that small shapes stay the same.
class Mercator final : public TurnProjection {
 public:
  /// Surface with a vertical or horizontal axis.
  /// @param is_transverse Whether the axis is horizontal.
  explicit Mercator(bool is_transverse) : TurnProjection{"Mercator", is_transverse} {}
  [[nodiscard]] Vector2 to_surface(const Vector3& ray) const override;
  void fill_rays(std::span<const double> a, std::span<const double> b, RayTable& rays) const override;

 protected:
  [[nodiscard]] CameraRig::Bounds turn_bounds(const CameraRig& rig, MessageLog& log) const override;
};

/// A cylinder seen from its back ("Panini"): wide views with straight vertical lines.
class Vedutismo final : public Projection {
 public:
  /// Cylinder with a vertical or horizontal axis.
  /// @param is_transverse Whether the axis is horizontal.
  explicit Vedutismo(bool is_transverse)
      : Projection{is_transverse ? "transverseVedutismo" : "vedutismo", is_transverse, true} {}
  [[nodiscard]] Vector2 to_surface(const Vector3& ray) const override;
  void fill_rays(std::span<const double> a, std::span<const double> b, RayTable& rays) const override;

 protected:
  [[nodiscard]] Layout arrange(const CameraRig& rig, int reference, const RenderOptions& options,
                               MessageLog& log) const override;
};

}  // namespace autopanostitch

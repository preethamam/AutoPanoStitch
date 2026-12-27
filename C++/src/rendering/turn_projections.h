#pragma once

#include "autopanostitch/projection.h"
#include "rendering/camera_rig.h"

namespace autopanostitch {

/// Projections onto a surface around an axis, which can show a full turn.
class TurnProjection : public Projection {
 protected:
  TurnProjection(const std::string& name, bool is_transverse);

  /// Azimuth range and the range of the second surface coordinate.
  [[nodiscard]] virtual CameraRig::Bounds turn_bounds(const CameraRig& rig, MessageLog& log) const = 0;
  /// Cut a range at the largest useful coordinate, with a warning.
  void limit_range(CameraRig::Bounds& bounds, double largest, int degrees, MessageLog& log) const;

  [[nodiscard]] Layout arrange(const CameraRig& rig, int reference, const RenderOptions& options,
                               MessageLog& log) const override;
};

class Cylindrical final : public TurnProjection {
 public:
  explicit Cylindrical(bool is_transverse) : TurnProjection{"Cylindrical", is_transverse} {}
  [[nodiscard]] Vector2 to_surface(const Vector3& ray) const override;
  void fill_rays(std::span<const double> a, std::span<const double> b, RayTable& rays) const override;

 protected:
  [[nodiscard]] CameraRig::Bounds turn_bounds(const CameraRig& rig, MessageLog& log) const override;
};

class Spherical final : public TurnProjection {
 public:
  explicit Spherical(bool is_transverse) : TurnProjection{"Spherical", is_transverse} {}
  [[nodiscard]] Vector2 to_surface(const Vector3& ray) const override;
  void fill_rays(std::span<const double> a, std::span<const double> b, RayTable& rays) const override;

 protected:
  [[nodiscard]] CameraRig::Bounds turn_bounds(const CameraRig& rig, MessageLog& log) const override;
};

class Mercator final : public TurnProjection {
 public:
  explicit Mercator(bool is_transverse) : TurnProjection{"Mercator", is_transverse} {}
  [[nodiscard]] Vector2 to_surface(const Vector3& ray) const override;
  void fill_rays(std::span<const double> a, std::span<const double> b, RayTable& rays) const override;

 protected:
  [[nodiscard]] CameraRig::Bounds turn_bounds(const CameraRig& rig, MessageLog& log) const override;
};

/// A cylinder seen from its back ("Panini"): wide views with straight vertical lines.
class Vedutismo final : public Projection {
 public:
  explicit Vedutismo(bool is_transverse)
      : Projection{is_transverse ? "transverseVedutismo" : "vedutismo", is_transverse, true} {}
  [[nodiscard]] Vector2 to_surface(const Vector3& ray) const override;
  void fill_rays(std::span<const double> a, std::span<const double> b, RayTable& rays) const override;

 protected:
  [[nodiscard]] Layout arrange(const CameraRig& rig, int reference, const RenderOptions& options,
                               MessageLog& log) const override;
};

}  // namespace autopanostitch

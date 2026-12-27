#pragma once

#include "autopanostitch/projection.h"

namespace autopanostitch {

/// Projections onto a plane. Images far from the center are stretched without limit, so the
/// bounds ignore the outermost points.
class PlaneProjection : public Projection {
 protected:
  using Projection::Projection;

  /// Depth of a ray in the view, NaN if the bounds must ignore it.
  [[nodiscard]] virtual double usable_depth(const Vector3& ray) const = 0;
  [[nodiscard]] virtual Matrix3 choose_view(const CameraRig& rig, const std::vector<Eigen::Matrix3Xd>& rays,
                                            int reference, const RenderOptions& options) const = 0;
  [[nodiscard]] virtual Limits adjust_limits(Limits limits, const CameraRig& rig, const Matrix3& view,
                                             const RenderOptions& options) const;

  [[nodiscard]] Layout arrange(const CameraRig& rig, int reference, const RenderOptions& options,
                               MessageLog& log) const override;
  /// View along the camera that gives the smallest canvas.
  [[nodiscard]] Matrix3 smallest_view(const CameraRig& rig, const std::vector<Eigen::Matrix3Xd>& rays,
                                      const RenderOptions& options) const;
  [[nodiscard]] virtual Limits view_limits(const std::vector<Eigen::Matrix3Xd>& rays, const Matrix3& view,
                                           const RenderOptions& options) const;
  [[nodiscard]] static Limits pad(Limits limits, const RenderOptions& options);
};

/// Perspective view: straight lines stay straight.
class Planar : public PlaneProjection {
 public:
  Planar() : Planar{true} {}
  [[nodiscard]] Vector2 to_surface(const Vector3& ray) const override;
  void fill_rays(std::span<const double> a, std::span<const double> b, RayTable& rays) const override;

 protected:
  explicit Planar(bool is_stretched) : PlaneProjection{"planar", false, is_stretched} {}
  [[nodiscard]] double usable_depth(const Vector3& ray) const override;
  [[nodiscard]] Matrix3 choose_view(const CameraRig& rig, const std::vector<Eigen::Matrix3Xd>& rays, int reference,
                                    const RenderOptions& options) const override;
  [[nodiscard]] Limits adjust_limits(Limits limits, const CameraRig& rig, const Matrix3& view,
                                     const RenderOptions& options) const override;
};

/// The common plane of a flat scan.
class FlatScan final : public Planar {
 public:
  FlatScan() : Planar{false} {}
  [[nodiscard]] Canvas create_canvas(const CameraRig& rig, int reference, const RenderOptions& options,
                                     MessageLog& log) const override;
  void center_frame(Matrix3& to_image, Vector2& origin, ImageSize size) const override;
  [[nodiscard]] bool centers_frames() const noexcept override { return true; }
};

/// Seen from the opposite pole of a sphere: angles stay the same.
class Stereographic : public PlaneProjection {
 public:
  Stereographic() : Stereographic{"stereographic"} {}
  [[nodiscard]] Vector2 to_surface(const Vector3& ray) const override;
  void fill_rays(std::span<const double> a, std::span<const double> b, RayTable& rays) const override;

 protected:
  explicit Stereographic(std::string name) : PlaneProjection{std::move(name), false, true} {}
  [[nodiscard]] double usable_depth(const Vector3& ray) const override;
  [[nodiscard]] Matrix3 choose_view(const CameraRig& rig, const std::vector<Eigen::Matrix3Xd>& rays, int reference,
                                    const RenderOptions& options) const override;
  [[nodiscard]] Limits view_limits(const std::vector<Eigen::Matrix3Xd>& rays, const Matrix3& view,
                                   const RenderOptions& options) const override;
};

/// Stereographic view straight down ("little planet").
class StereographicDown final : public Stereographic {
 public:
  StereographicDown() : Stereographic{"stereographicDown"} {}

 protected:
  [[nodiscard]] Matrix3 choose_view(const CameraRig& rig, const std::vector<Eigen::Matrix3Xd>& rays, int reference,
                                    const RenderOptions& options) const override;
};

}  // namespace autopanostitch

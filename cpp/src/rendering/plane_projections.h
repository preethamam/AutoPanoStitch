#pragma once

#include "autopanostitch/projection.h"

namespace autopanostitch {

/// Projections onto a plane. Images far from the center are stretched without limit, so the
/// bounds ignore the outermost points.
class PlaneProjection : public Projection {
 protected:
  using Projection::Projection;

  /// Depth of a ray in the view, NaN if the bounds must ignore it.
  /// @param ray Direction in the view.
  /// @return Divisor that brings the ray to the plane.
  [[nodiscard]] virtual double usable_depth(const Vector3& ray) const = 0;
  /// Rotation from the world to the view; the plane is at right angles to its z-axis.
  /// @param rig Cameras of the panorama.
  /// @param rays World rays of each image.
  /// @param reference Position of the reference image.
  /// @param options Resolution, margins and the settings of the user.
  /// @return The view.
  [[nodiscard]] virtual Matrix3 choose_view(const CameraRig& rig, const std::vector<Eigen::Matrix3Xd>& rays,
                                            int reference, const RenderOptions& options) const = 0;
  /// Last change of the limits before the margin is added; none by default.
  /// @param limits Limits so far.
  /// @param rig Cameras of the panorama.
  /// @param view Rotation from the world to the view.
  /// @param options Resolution, margins and the settings of the user.
  /// @return The new limits.
  [[nodiscard]] virtual Limits adjust_limits(Limits limits, const CameraRig& rig, const Matrix3& view,
                                             const RenderOptions& options) const;

  [[nodiscard]] Layout arrange(const CameraRig& rig, int reference, const RenderOptions& options,
                               MessageLog& log) const override;
  /// View along the camera that gives the smallest canvas.
  /// @param rig Cameras of the panorama.
  /// @param rays World rays of each image.
  /// @param options Resolution, margins and the settings of the user.
  /// @return Rotation from the world to the view.
  [[nodiscard]] Matrix3 smallest_view(const CameraRig& rig, const std::vector<Eigen::Matrix3Xd>& rays,
                                      const RenderOptions& options) const;
  /// Limits of the rays in a view, without the outermost ones.
  /// @param rays World rays of each image.
  /// @param view Rotation from the world to the view.
  /// @param options Resolution, margins and the settings of the user.
  /// @return Limits in units of the plane.
  [[nodiscard]] virtual Limits view_limits(const std::vector<Eigen::Matrix3Xd>& rays, const Matrix3& view,
                                           const RenderOptions& options) const;
  /// Add the margin and the border.
  /// @param limits Limits so far.
  /// @param options Resolution, margins and the settings of the user.
  /// @return The enlarged limits.
  [[nodiscard]] static Limits pad(Limits limits, const RenderOptions& options);
};

/// Perspective view: straight lines stay straight.
class Planar : public PlaneProjection {
 public:
  /// Perspective view of a rotating camera.
  Planar() : Planar{true} {}
  [[nodiscard]] Vector2 to_surface(const Vector3& ray) const override;
  void fill_rays(std::span<const double> a, std::span<const double> b, RayTable& rays) const override;

 protected:
  /// `is_stretched` is false for flat scans, which need no size limit.
  /// @param is_stretched Whether the canvas needs a size limit.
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
  /// Has the name "planar", too, but no size limit.
  FlatScan() : Planar{false} {}
  [[nodiscard]] Canvas create_canvas(const CameraRig& rig, int reference, const RenderOptions& options,
                                     MessageLog& log) const override;
  void center_frame(Matrix3& to_image, Vector2& origin, ImageSize size) const override;
  [[nodiscard]] bool centers_frames() const noexcept override { return true; }
};

/// Seen from the opposite pole of a sphere: angles stay the same.
class Stereographic : public PlaneProjection {
 public:
  /// View with the smallest canvas.
  Stereographic() : Stereographic{"stereographic"} {}
  [[nodiscard]] Vector2 to_surface(const Vector3& ray) const override;
  void fill_rays(std::span<const double> a, std::span<const double> b, RayTable& rays) const override;

 protected:
  /// For the derived class with another name.
  /// @param name Name of the projection.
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
  /// Always looks straight down.
  StereographicDown() : Stereographic{"stereographicDown"} {}

 protected:
  [[nodiscard]] Matrix3 choose_view(const CameraRig& rig, const std::vector<Eigen::Matrix3Xd>& rays, int reference,
                                    const RenderOptions& options) const override;
};

}  // namespace autopanostitch

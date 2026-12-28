#pragma once

#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "autopanostitch/canvas.h"
#include "autopanostitch/message_log.h"
#include "autopanostitch/render_options.h"

namespace autopanostitch {

class CameraRig;

/// A surface that shows the scene. The forward formula to_surface() and the inverse one
/// fill_rays() of each projection belong together.
class Projection : public std::enable_shared_from_this<Projection> {
 public:
  virtual ~Projection() = default;
  Projection(const Projection&) = delete;
  Projection(Projection&&) = delete;
  Projection& operator=(const Projection&) = delete;
  Projection& operator=(Projection&&) = delete;

  /// @return Name as in the setting panorama.projection.
  [[nodiscard]] const std::string& name() const noexcept { return name_; }
  /// @return true: the axis of the surface is horizontal; right and down are swapped.
  [[nodiscard]] bool is_transposed() const noexcept { return is_transposed_; }
  /// @return true: strongly stretched, so that the canvas needs a size limit.
  [[nodiscard]] bool is_stretched() const noexcept { return is_stretched_; }

  /// Surface position of a ray in the view, NaN if the surface does not show it.
  /// @param ray Direction in the view: x points right, y down and z forward.
  /// @return Horizontal and vertical position, in radians or in units of a plane.
  [[nodiscard]] virtual Vector2 to_surface(const Vector3& ray) const = 0;
  /// Rays for all combinations of the surface positions a and b.
  /// @param a Positions along the first coordinate of to_surface().
  /// @param b Positions along the second one.
  /// @param rays Empty table that gets the rays.
  virtual void fill_rays(std::span<const double> a, std::span<const double> b, RayTable& rays) const = 0;

  /// Tight canvas for some cameras.
  /// @param rig Cameras of the panorama.
  /// @param reference Position of the reference image.
  /// @param options Resolution, margins and the settings of the user.
  /// @param log Gets the warnings about hidden parts.
  /// @return Canvas at full size that contains all visible image pixels.
  [[nodiscard]] virtual Canvas create_canvas(const CameraRig& rig, int reference, const RenderOptions& options,
                                             MessageLog& log) const;

  /// Move the origin of the rays for one image; only flat scans do that.
  /// @param to_image Matrix from the rays to the image; changed.
  /// @param origin Surface position of the first pixel; changed.
  /// @param size Size of the image.
  virtual void center_frame(Matrix3& to_image, Vector2& origin, ImageSize size) const;
  /// @return Whether center_frame() changes something, so that every image has its own rays.
  [[nodiscard]] virtual bool centers_frames() const noexcept { return false; }

  /// Projection with a name of names(), or a second name such as "littlePlanet".
  /// Throws std::invalid_argument for an unknown name.
  /// @param name Name of a projection, not "auto" or "all".
  /// @return The projection.
  [[nodiscard]] static std::shared_ptr<const Projection> create(const std::string& name);
  /// @return Plane of a flat scan.
  [[nodiscard]] static std::shared_ptr<const Projection> create_flat();
  /// @return All names, for the setting "all".
  [[nodiscard]] static const std::vector<std::string>& names();
  /// Planar if no image is stretched more than 2 times, otherwise cylindrical or spherical.
  /// @param rig Cameras of the panorama.
  /// @param log Gets the choice and the angles behind it.
  /// @return The projection.
  [[nodiscard]] static std::shared_ptr<const Projection> choose(const CameraRig& rig, MessageLog& log);

 protected:
  /// For the derived classes; see the functions with the same names.
  /// @param name Name as in the setting panorama.projection.
  /// @param is_transposed Whether the axis of the surface is horizontal.
  /// @param is_stretched Whether the canvas needs a size limit.
  Projection(std::string name, bool is_transposed, bool is_stretched)
      : name_{std::move(name)}, is_transposed_{is_transposed}, is_stretched_{is_stretched} {}

  /// Limits of a rectangle on the surface.
  struct Limits {
    Vector2 low;
    Vector2 high;
  };
  /// View and limits of a canvas.
  struct Layout {
    std::vector<Camera> cameras{};
    Matrix3 view = Matrix3::Identity();
    Limits limits{};
    double period = std::numeric_limits<double>::infinity();
    double edge_pad = 0;
  };

  /// Choose the view and the limits of the canvas for some cameras.
  /// @param rig Cameras of the panorama.
  /// @param reference Position of the reference image.
  /// @param options Resolution, margins and the settings of the user.
  /// @param log Gets the warnings about hidden parts.
  /// @return View, limits and the cameras that belong to them.
  [[nodiscard]] virtual Layout arrange(const CameraRig& rig, int reference, const RenderOptions& options,
                                       MessageLog& log) const = 0;

  /// Limits of all images, cut at the largest coordinates that make sense.
  /// @param rig Cameras of the panorama.
  /// @param view Rotation from the world to the view.
  /// @param largest Largest useful coordinates in both directions.
  /// @param hidden_part Text for the warning if images reach beyond them.
  /// @param log Gets the messages.
  /// @return Limits in the units of to_surface().
  [[nodiscard]] Limits surface_limits(const CameraRig& rig, const Matrix3& view, const Vector2& largest,
                                      const char* hidden_part, MessageLog& log) const;
  /// Warn that a part of the scene, such as "more than 85 deg above or below the horizon", is not shown.
  /// @param hidden_part Description of the part.
  /// @param log Gets the messages.
  void warn_hidden(const std::string& hidden_part, MessageLog& log) const;

 private:
  std::string name_;
  bool is_transposed_;
  bool is_stretched_;
};

}  // namespace autopanostitch

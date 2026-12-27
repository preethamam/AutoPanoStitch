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

  /// Name as in the setting panorama.projection.
  [[nodiscard]] const std::string& name() const noexcept { return name_; }
  /// true: the axis of the surface is horizontal; right and down are swapped.
  [[nodiscard]] bool is_transposed() const noexcept { return is_transposed_; }
  /// true: strongly stretched, so that the canvas needs a size limit.
  [[nodiscard]] bool is_stretched() const noexcept { return is_stretched_; }

  /// Surface position of a ray in the view, NaN if the surface does not show it.
  [[nodiscard]] virtual Vector2 to_surface(const Vector3& ray) const = 0;
  /// Rays for all combinations of the surface positions a and b.
  virtual void fill_rays(std::span<const double> a, std::span<const double> b, RayTable& rays) const = 0;

  /// Tight canvas for some cameras.
  [[nodiscard]] virtual Canvas create_canvas(const CameraRig& rig, int reference, const RenderOptions& options,
                                             MessageLog& log) const;

  /// Move the origin of the rays for one image; only flat scans do that.
  virtual void center_frame(Matrix3& to_image, Vector2& origin, ImageSize size) const;
  [[nodiscard]] virtual bool centers_frames() const noexcept { return false; }

  /// Projection with a name of names(), or a second name such as "littlePlanet".
  [[nodiscard]] static std::shared_ptr<const Projection> create(const std::string& name);
  /// Plane of a flat scan.
  [[nodiscard]] static std::shared_ptr<const Projection> create_flat();
  /// All names, for the setting "all".
  [[nodiscard]] static const std::vector<std::string>& names();
  /// Planar if no image is stretched more than 2 times, otherwise cylindrical or spherical.
  [[nodiscard]] static std::shared_ptr<const Projection> choose(const CameraRig& rig, MessageLog& log);

 protected:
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

  [[nodiscard]] virtual Layout arrange(const CameraRig& rig, int reference, const RenderOptions& options,
                                       MessageLog& log) const = 0;

  /// Limits of all images, cut at the largest coordinates that make sense.
  [[nodiscard]] Limits surface_limits(const CameraRig& rig, const Matrix3& view, const Vector2& largest,
                                      const char* hidden_part, MessageLog& log) const;
  void warn_hidden(const std::string& hidden_part, MessageLog& log) const;

 private:
  std::string name_;
  bool is_transposed_;
  bool is_stretched_;
};

}  // namespace autopanostitch

#pragma once

#include <array>
#include <memory>
#include <string>
#include <vector>

#include "autopanostitch/camera.h"
#include "autopanostitch/canvas.h"
#include "autopanostitch/device_pool.h"
#include "autopanostitch/message_log.h"
#include "autopanostitch/raster.h"
#include "autopanostitch/render_options.h"

namespace autopanostitch {

class CameraRig;
class Coverage;

/// A drawn panorama without its empty border.
struct RenderedPanorama {
  Raster picture;
  /// Projection that was used: "auto" and wide planar panoramas get another one.
  std::string projection;
  Canvas canvas;
  /// Position of the picture on the canvas.
  int top = 0;
  int left = 0;
  /// Color channels of the gains, one entry per image.
  std::vector<std::array<float, 3>> gains;
};

/// Draws a panorama: canvas, size, gains and blending.
class PanoramaRenderer {
 public:
  /// `devices` must exist as long as the renderer.
  PanoramaRenderer(const RenderOptions& options, const DevicePool& devices) : options_{options}, devices_{devices} {}

  /// Draw images with their cameras. `projection` is a name of Projection::names() or "auto".
  [[nodiscard]] RenderedPanorama render(const std::vector<const Raster*>& images, const std::vector<Camera>& cameras,
                                        int reference, const std::string& projection, MessageLog& log) const;

 private:
  [[nodiscard]] std::shared_ptr<const Projection> choose_projection(const CameraRig& rig, const std::string& name,
                                                                    MessageLog& log) const;
  /// Factor that brings the panorama to the size limits.
  [[nodiscard]] double output_scale(const Canvas& canvas, const Coverage& coverage) const;

  RenderOptions options_;
  const DevicePool& devices_;
};

}  // namespace autopanostitch

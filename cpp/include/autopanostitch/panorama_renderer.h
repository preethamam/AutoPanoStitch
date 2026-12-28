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
  /// The panorama in RGB.
  Raster picture;
  /// Projection that was used: "auto" and wide planar panoramas get another one.
  std::string projection;
  /// The whole canvas, which maps the pictures to the images.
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
  /// @param options Settings of the drawing; the renderer keeps a copy.
  /// @param devices GPUs that may help.
  PanoramaRenderer(const RenderOptions& options, const DevicePool& devices) : options_{options}, devices_{devices} {}

  /// Draw images with their cameras. `projection` is a name of Projection::names() or "auto".
  /// @param images RGB images of the panorama.
  /// @param cameras One camera per image, for the sizes of these images.
  /// @param reference Position of the reference image in `images`.
  /// @param projection Name of the wanted projection; flat scenes ignore it.
  /// @param log Gets the messages.
  /// @return The panorama and what is needed to annotate it.
  [[nodiscard]] RenderedPanorama render(const std::vector<const Raster*>& images, const std::vector<Camera>& cameras,
                                        int reference, const std::string& projection, MessageLog& log) const;

 private:
  /// The projection with a name, or the one that suits the images for "auto". Planar panoramas of 180 degrees or more
  /// become cylindrical if the setting panorama.planarWideAction says so.
  /// @param rig Cameras of the panorama.
  /// @param name Name of a projection, or "auto".
  /// @param log Gets the messages.
  /// @return The projection to draw.
  [[nodiscard]] std::shared_ptr<const Projection> choose_projection(const CameraRig& rig, const std::string& name,
                                                                    MessageLog& log) const;
  /// Factor that brings the panorama to the size limits.
  /// @param canvas Canvas at full size.
  /// @param coverage Part of the canvas that each image covers.
  /// @return Factor of at most 1 for both sides.
  [[nodiscard]] double output_scale(const Canvas& canvas, const Coverage& coverage) const;

  RenderOptions options_;
  const DevicePool& devices_;
};

}  // namespace autopanostitch

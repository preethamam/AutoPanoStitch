#pragma once

#include <vector>

#include "autopanostitch/canvas.h"
#include "autopanostitch/device_pool.h"
#include "autopanostitch/gain_compensator.h"
#include "autopanostitch/message_log.h"
#include "autopanostitch/raster.h"
#include "autopanostitch/render_options.h"

namespace autopanostitch {

class Coverage;
struct Box;

/// Draws the images on the canvas and hides their borders. Large panoramas are blended in
/// tiles, which the GPUs share; the tiles do not change the result.
class Blender {
 public:
  /// The blended canvas and the part of it that the images cover.
  struct Result {
    /// The whole canvas in RGB.
    Raster panorama;
    /// Rows and columns with image pixels; negative without any.
    int top = -1;
    int bottom = -1;
    int left = -1;
    int right = -1;
  };

  /// `devices` must exist as long as the blender.
  /// @param options Settings of the drawing; the blender keeps a copy.
  /// @param devices GPUs that may help; without any, the CPU blends all tiles.
  Blender(const RenderOptions& options, const DevicePool& devices);

  /// Draw all images on the canvas and blend them.
  /// @param images RGB images in the order of the cameras of the canvas.
  /// @param canvas Size of the panorama and its mapping to the images.
  /// @param coverage Part of the canvas that each image covers.
  /// @param gains One factor per image and color channel.
  /// @param log Gets the running times and warnings.
  /// @return The canvas, and the rows and columns with image pixels.
  [[nodiscard]] Result blend(const std::vector<const Raster*>& images, const Canvas& canvas, const Coverage& coverage,
                             const GainCompensator::Gains& gains, MessageLog& log) const;

 private:
  /// The state of one call of blend().
  class Run;

  RenderOptions options_;
  const DevicePool& devices_;
};

}  // namespace autopanostitch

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
  struct Result {
    Raster panorama;
    /// Rows and columns with image pixels; negative without any.
    int top = -1;
    int bottom = -1;
    int left = -1;
    int right = -1;
  };

  /// `devices` must exist as long as the blender.
  Blender(const RenderOptions& options, const DevicePool& devices);

  [[nodiscard]] Result blend(const std::vector<const Raster*>& images, const Canvas& canvas, const Coverage& coverage,
                             const GainCompensator::Gains& gains, MessageLog& log) const;

 private:
  class Run;

  RenderOptions options_;
  const DevicePool& devices_;
};

}  // namespace autopanostitch

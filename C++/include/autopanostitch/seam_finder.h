#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "autopanostitch/canvas.h"
#include "autopanostitch/gain_compensator.h"
#include "autopanostitch/raster.h"
#include "autopanostitch/settings.h"

namespace autopanostitch {

/// Which image is shown where, on a reduced copy of the canvas, and the gains of image blocks.
struct Seams {
  int height = 0;
  int width = 0;
  /// Image number + 1 for each reduced pixel, 0: none.
  std::vector<std::uint16_t> labels;
  /// Canvas pixels per reduced pixel [x y].
  Vector2 step = Vector2::Ones();
  /// Blocks of each image, one map of block_height x block_width after another; empty: no gains.
  std::vector<float> block_gains;
  int block_height = 0;
  int block_width = 0;
  /// Canvas pixels per block [x y].
  Vector2 block_step = Vector2::Ones();
};

/// Decides which image is shown at each pixel.
class SeamFinder {
 public:
  virtual ~SeamFinder() = default;
  SeamFinder(const SeamFinder&) = delete;
  SeamFinder(SeamFinder&&) = delete;
  SeamFinder& operator=(const SeamFinder&) = delete;
  SeamFinder& operator=(SeamFinder&&) = delete;

  /// Nothing if the images are averaged instead.
  [[nodiscard]] virtual std::optional<Seams> find(const std::vector<const Raster*>& images, const Canvas& canvas,
                                                  const Coverage& coverage,
                                                  const GainCompensator::Gains& gains) const = 0;

  /// Finder chosen by the setting blending.seamFinder.
  [[nodiscard]] static std::unique_ptr<SeamFinder> create(const std::string& name, const GainsSettings& settings);

 protected:
  SeamFinder() = default;
};

}  // namespace autopanostitch

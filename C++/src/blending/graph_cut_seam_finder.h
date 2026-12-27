#pragma once

#include <cstdint>
#include <vector>

#include "autopanostitch/seam_finder.h"
#include "rendering/canvas_layer.h"

namespace autopanostitch {

/// Cuts the images where their difference is smallest, on a reduced canvas. Before that it
/// makes blocks of the images equally bright, which also removes vignetting.
class GraphCutSeamFinder final : public SeamFinder {
 public:
  explicit GraphCutSeamFinder(const GainsSettings& settings);

  [[nodiscard]] std::optional<Seams> find(const std::vector<const Raster*>& images, const Canvas& canvas,
                                          const Coverage& coverage, const GainCompensator::Gains& gains) const override;

 private:
  using Mask = std::vector<std::uint8_t>;

  /// Part of the canvas where two images compete, row by row.
  struct Overlap {
    int height = 0;
    int width = 0;
    std::vector<float> cost;
    Mask area;
    Mask from_new;  // belongs to the new image in any case
    Mask from_old;
  };

  void find_block_gains(const std::vector<CanvasLayer>& layers, Seams& seams) const;
  void smooth_block_gains(const CanvasLayer& layer, const Seams& seams, const double* solution, float* map) const;
  static void apply_block_gains(CanvasLayer& layer, const Seams& seams, const float* map);
  static void cut(const std::vector<CanvasLayer>& layers, Seams& seams);
  /// Order of the images by the middle of their pixels.
  [[nodiscard]] static std::vector<std::size_t> from_left_to_right(const std::vector<CanvasLayer>& layers);

  /// The pixels that get the new image: first on a coarse grid, then only near this cut.
  [[nodiscard]] static Mask cut_near_coarse_seam(Overlap overlap);
  [[nodiscard]] static Mask minimum_cut(const Overlap& overlap);
  /// Pixels with a set pixel at most `reach` rows and columns away.
  [[nodiscard]] static Mask dilate(const Mask& mask, int height, int width, int reach);
  [[nodiscard]] static bool any(const Mask& mask) noexcept;

  bool uses_blocks_;
  double sigma_n_;
  double sigma_g_;
};

/// Averages the images instead.
class NoSeamFinder final : public SeamFinder {
 public:
  [[nodiscard]] std::optional<Seams> find(const std::vector<const Raster*>& images, const Canvas& canvas,
                                          const Coverage& coverage, const GainCompensator::Gains& gains) const override;
};

}  // namespace autopanostitch

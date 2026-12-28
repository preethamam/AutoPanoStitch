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
  /// Takes the standard deviations and whether blocks get gains from the settings.
  /// @param settings Settings of the user; the needed values are copied.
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

  /// Gains of all blocks, computed like those of the images: overlapping blocks become equally bright.
  /// @param layers The images on the reduced canvas.
  /// @param seams Gets the gains and the size of their map.
  void find_block_gains(const std::vector<CanvasLayer>& layers, Seams& seams) const;
  /// Smooth the gains of one image over its neighboring blocks; blocks without the image do not count.
  /// @param layer One image on the reduced canvas.
  /// @param seams Size of the map.
  /// @param solution Gains of its blocks before the smoothing.
  /// @param map Gets the smooth gains.
  void smooth_block_gains(const CanvasLayer& layer, const Seams& seams, const double* solution, float* map) const;
  /// Multiply the colors of an image by its gains, interpolated between the blocks.
  /// @param layer One image on the reduced canvas; its colors are changed.
  /// @param seams Size of the map.
  /// @param map Gains of its blocks.
  static void apply_block_gains(CanvasLayer& layer, const Seams& seams, const float* map);
  /// Place the images one after another, and cut each one against those placed before.
  /// @param layers The images on the reduced canvas.
  /// @param seams Gets the label of each pixel.
  static void cut(const std::vector<CanvasLayer>& layers, Seams& seams);
  /// Order of the images by the middle of their pixels.
  /// @param layers The images on the reduced canvas.
  /// @return Positions of the images that are on the canvas.
  [[nodiscard]] static std::vector<std::size_t> from_left_to_right(const std::vector<CanvasLayer>& layers);

  /// The pixels that get the new image: first on a coarse grid, then only near this cut.
  /// @param overlap Part of the canvas where two images compete.
  /// @return 1 where the new image is shown.
  [[nodiscard]] static Mask cut_near_coarse_seam(Overlap overlap);
  /// The pixels of an overlap that get the new image, so that the cut costs least.
  /// @param overlap Part of the canvas where two images compete.
  /// @return 1 where the new image is shown.
  [[nodiscard]] static Mask minimum_cut(const Overlap& overlap);
  /// Pixels with a set pixel at most `reach` rows and columns away.
  /// @param mask Pixels row by row.
  /// @param height Number of rows.
  /// @param width Number of columns.
  /// @param reach Distance in pixels.
  /// @return The enlarged mask.
  [[nodiscard]] static Mask dilate(const Mask& mask, int height, int width, int reach);
  /// Whether a pixel is set.
  /// @param mask Pixels to look at.
  /// @return false: all are 0.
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

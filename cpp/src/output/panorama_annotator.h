#pragma once

#include <cstdint>
#include <vector>

#include "autopanostitch/panorama_renderer.h"
#include "output/painter.h"
#include "rendering/coverage.h"
#include "rendering/pixel_functions.h"

namespace autopanostitch {

/// Draws the outlines and numbers of the images on a panorama. The outlines follow the border of
/// the warped images pixel by pixel.
class PanoramaAnnotator {
 public:
  /// Chooses what is drawn.
  /// @param shows_outlines Whether the borders of the images are drawn.
  /// @param shows_numbers Whether the numbers of the images are drawn.
  PanoramaAnnotator(bool shows_outlines, bool shows_numbers)
      : shows_outlines_{shows_outlines}, shows_numbers_{shows_numbers} {}

  /// Annotated copy of the picture.
  /// @param panorama Picture with its canvas.
  /// @return The changed copy.
  [[nodiscard]] Raster annotate(const RenderedPanorama& panorama) const;

  /// Different bright colors, the same in every run.
  /// @param count Number of colors.
  /// @return The colors.
  [[nodiscard]] static std::vector<Painter::Ink> bright_colors(std::size_t count);

 private:
  /// Color the pixels that are inside of a warped image and at most `width` pixels away from a
  /// pixel outside of it: the line starts at the outermost pixels of the image and grows inwards
  /// only. Where the canvas cuts an image, it has no border.
  /// @param panorama Picture with its canvas.
  /// @param coverage Part of the canvas that each image covers.
  /// @param width Width of the lines in pixels.
  /// @param picture Copy of the picture to draw on.
  static void draw_outlines(const RenderedPanorama& panorama, const Coverage& coverage, int width, Raster& picture);
  /// Marks the pixels of a box on the canvas that belong to the outline of an image. `rays` start
  /// `width` pixels before `area`, which contains the box.
  /// @param rays Rays of the area and of the pixels around it.
  /// @param frame Mapping from the rays to the image.
  /// @param area Part of the canvas that the rays belong to.
  /// @param box Part whose pixels are wanted.
  /// @param width Width of the line in pixels.
  /// @param border Gets 1 for each pixel of the outline, row by row.
  static void find_border(const RayView& rays, const ImageFrame& frame, const Box& area, const Box& box, int width,
                          std::vector<std::uint8_t>& border);
  /// Position after full turns that lies in the first one.
  /// @param point Position on the canvas in pixels.
  /// @param canvas Canvas with the length of a full turn.
  /// @return The moved position.
  [[nodiscard]] static Vector2 first_turn(Vector2 point, const Canvas& canvas);

  bool shows_outlines_;
  bool shows_numbers_;
};

}  // namespace autopanostitch

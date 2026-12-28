#pragma once

#include "autopanostitch/settings.h"

namespace autopanostitch {

/// Everything that decides how a panorama is drawn.
struct RenderOptions {
  RenderOptions() = default;
  /// The settings of the user; `pixels` is the focal length of the reference image.
  /// @param settings The groups panorama, gains and blending are copied.
  /// @param pixels Resolution of the panorama in pixels per radian.
  RenderOptions(const Settings& settings, double pixels)
      : resolution{pixels}, panorama{settings.panorama}, gains{settings.gains}, blending{settings.blending} {}

  /// Pixels per radian or per unit of a plane.
  double resolution = 1000;
  /// Projection, view and size limits.
  PanoramaSettings panorama;
  /// Gain compensation.
  GainsSettings gains;
  /// Seams and blending.
  BlendingSettings blending;
  /// Largest canvas of the strongly stretched projections in megapixels.
  double max_megapixels = 50;
  /// Margin around the images, as a fraction of the size.
  double margin = 0.01;
  /// Extra border of the planar and stereographic projections in pixels.
  double edge_pad = 24;
  /// Height limit of the planar projection relative to the scene, unless it is shown in full.
  double planar_stretch = 1.2;
  /// Percentiles of the image points that set the bounds of the planar and stereographic projections.
  double low_percentile = 1;
  double high_percentile = 99;
  /// Largest coordinate of these bounds.
  double largest_coordinate = 8;
  /// Side of the tiles in pixels; 0: chosen from the free memory. It does not change the result.
  int tile_size = 0;
};

}  // namespace autopanostitch

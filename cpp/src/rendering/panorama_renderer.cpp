#include "autopanostitch/panorama_renderer.h"

#include <tbb/parallel_for.h>

#include <algorithm>
#include <cmath>
#include <cstring>

#include "autopanostitch/blender.h"
#include "autopanostitch/projection.h"
#include "images/image_resizer.h"
#include "rendering/camera_rig.h"
#include "rendering/coverage.h"
#include "utils/rotation.h"
#include "utils/stopwatch.h"

namespace autopanostitch {

RenderedPanorama PanoramaRenderer::render(const std::vector<const Raster*>& images, const std::vector<Camera>& cameras,
                                          int reference, const std::string& projection, MessageLog& log) const {
  RenderOptions options = options_;
  const auto sizes_of = [](const std::vector<const Raster*>& list) {
    std::vector<ImageSize> sizes;
    for (const Raster* image : list) sizes.push_back({image->height(), image->width()});
    return sizes;
  };

  // Canvas; smaller images if the panorama has to be reduced
  const Stopwatch canvas_time;
  const CameraRig rig{cameras, sizes_of(images)};
  const std::shared_ptr<const Projection> surface = choose_projection(rig, projection, log);
  Canvas canvas = surface->create_canvas(rig, reference, options, log);
  auto coverage = std::make_unique<Coverage>(canvas);
  std::vector<Raster> smaller(images.size());
  std::vector<const Raster*> used = images;
  if (const double scale = output_scale(canvas, *coverage); scale < 1) {
    // Reducing the images first avoids aliasing and saves time and memory
    tbb::parallel_for(std::size_t{0}, images.size(), [&](std::size_t i) {
      const auto reduced = [scale](int side) { return std::max(2, static_cast<int>(std::lround(side * scale))); };
      smaller[i] = ImageResizer::resize_to(*images[i], reduced(images[i]->height()), reduced(images[i]->width()));
      used[i] = &smaller[i];
    });
    MessageLog repeated;  // the same messages as before
    const CameraRig small_rig{Camera::scaled(cameras, reference, rig.sizes(), sizes_of(used)), sizes_of(used)};
    options.resolution *= scale;
    canvas = surface->create_canvas(small_rig, reference, options, repeated);
    coverage = std::make_unique<Coverage>(canvas);
  }
  log.add("Panorama canvas of {} x {} pixels: {:.3f} seconds\n", canvas.size.width, canvas.size.height,
          canvas_time.seconds());

  GainCompensator::Gains gains(images.size(), {1, 1, 1});
  if (options.gains.enabled) {
    const Stopwatch time;
    gains = GainCompensator{options.gains}.compute(used, canvas, *coverage);
    log.add("Gain compensation: {:.3f} seconds\n", time.seconds());
  }
  const Stopwatch blending_time;
  Blender::Result blended = Blender{options, devices_}.blend(used, canvas, *coverage, gains, log);

  // Remove the empty border: the outermost image pixels touch the edges
  RenderedPanorama result{{}, surface->name(), std::move(canvas), 0, 0, std::move(gains)};
  const int height = blended.bottom - blended.top + 1;
  const int width = blended.right - blended.left + 1;
  if (blended.top < 0 || (height == blended.panorama.height() && width == blended.panorama.width())) {
    result.picture = std::move(blended.panorama);
  } else {
    result.top = blended.top;
    result.left = blended.left;
    result.picture = Raster{height, width, 3};
    tbb::parallel_for(0, height, [&](int y) {
      std::memcpy(result.picture.row(y),
                  blended.panorama.row(blended.top + y) + 3 * static_cast<std::ptrdiff_t>(blended.left),
                  result.picture.stride());
    });
  }
  log.add("Rendering with {} blending: {:.3f} seconds\n", options.blending.method.value(), blending_time.seconds());
  return result;
}

std::shared_ptr<const Projection> PanoramaRenderer::choose_projection(const CameraRig& rig, const std::string& name,
                                                                      MessageLog& log) const {
  if (rig.is_planar()) return Projection::create_flat();
  std::shared_ptr<const Projection> projection =
      name == "auto" ? Projection::choose(rig, log) : Projection::create(name);
  if (projection->name() != "planar" || !rig.exceeds_plane()) return projection;
  const bool changes = options_.panorama.planar_wide_action.value() == "cylindrical";
  log.warn("Panorama spans {:.0f} deg horizontally; a planar projection must stay below 180 deg. {}",
           Rotation::degrees(rig.span()),
           changes ? "Rendering cylindrical instead." : "Parts of the scene will be missing.");
  return changes ? Projection::create("cylindrical") : projection;
}

double PanoramaRenderer::output_scale(const Canvas& canvas, const Coverage& coverage) const {
  const PanoramaSettings& settings = options_.panorama;
  double scale = std::min(1.0, settings.scale / 100);
  if (canvas.projection->is_stretched())
    scale = std::min(scale, std::sqrt(options_.max_megapixels * 1e6 /
                                      (static_cast<double>(canvas.size.height) * canvas.size.width)));
  const double max_height = settings.max_height;
  const double max_width = settings.max_width;
  if (std::isinf(max_height) && std::isinf(max_width)) return scale;

  // The limits apply to the panorama without its empty border
  int top = canvas.size.height;
  int left = canvas.size.width;
  int bottom = -1;
  int right = -1;
  for (const Box& box : coverage.boxes({0, canvas.size.height - 1, 0, canvas.size.width - 1})) {
    if (box.empty()) continue;
    top = std::min(top, box.top);
    left = std::min(left, box.left);
    bottom = std::max(bottom, box.bottom);
    right = std::max(right, box.right);
  }
  if (bottom < 0) return scale;
  const auto fit = [&](double length, double canvas_length, double limit) {
    // Pixels that do not shrink with the panorama: 2 for rounding, and the border where the
    // images reach the edge of the canvas
    const double padding = length >= canvas_length - 1 ? 2 * canvas.edge_pad + 2 : 2;
    if (length * scale + padding - 2 > limit) scale = std::min(scale, std::max(limit - padding, 1.0) / length);
  };
  fit(bottom - top + 1, canvas.size.height, max_height);
  fit(right - left + 1, canvas.size.width, max_width);
  return scale;
}

}  // namespace autopanostitch

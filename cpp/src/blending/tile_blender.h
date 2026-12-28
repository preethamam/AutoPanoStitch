#pragma once

#include <algorithm>
#include <cmath>
#include <vector>

#include "blending/tile_functions.h"
#include "blending/tile_job.h"

namespace autopanostitch {

/// Blends one tile. `Backend` runs the calculations for all pixels of an area and owns the
/// memory; there is one for the CPU and one for CUDA, and everything else is the same.
template <typename Backend>
class TileBlender {
 public:
  /// `backend` must exist as long as the blender.
  /// @param backend Runs the calculations and owns the memory.
  explicit TileBlender(Backend& backend) : backend_{backend} {}

  /// Write the colors to `to`, whose rows are `stride` bytes apart.
  /// @param job The tile, its images and the settings.
  /// @param to First pixel of the written part, in main memory.
  /// @param stride Bytes from one row to the next.
  /// @return Rows and columns with image pixels.
  CoveredLines blend(const TileJob& job, std::uint8_t* to, std::size_t stride) {
    const auto start = backend_.mark();
    const std::size_t pixels = area(job.height, job.width);
    const std::vector<Placed> images = place(job);
    const std::size_t inner = area(job.inner_top, job.width) + static_cast<std::size_t>(job.inner_left);
    Finish finish{};
    finish.divides = job.mode == BlendMode::linear;
    if (job.mode == BlendMode::seams || job.mode == BlendMode::average) {
      float* total = backend_.template zeros<float>(pixels);
      finish.from = blend_bands(job, images, total) + inner;
      finish.total = total + inner;
    } else {
      Vec4* sum = backend_.template zeros<Vec4>(pixels);
      for (std::size_t k = 0; k < images.size(); ++k)
        backend_.run(job.images[k].height, job.images[k].width, Overlay{images[k], job.mode, sum});
      finish.from = sum + inner;
    }
    CoveredLines covered{std::vector<std::uint8_t>(static_cast<std::size_t>(job.inner_height)),
                         std::vector<std::uint8_t>(static_cast<std::size_t>(job.inner_width))};
    finish.tile_width = job.width;
    finish.width = job.inner_width;
    finish.background = job.background;
    finish.to = backend_.template take<std::uint8_t>(3 * area(job.inner_height, job.inner_width));
    finish.rows = backend_.template zeros<std::uint8_t>(covered.rows.size());
    finish.columns = backend_.template zeros<std::uint8_t>(covered.columns.size());
    backend_.run(job.inner_height, job.inner_width, finish);
    backend_.download(finish.to, static_cast<std::size_t>(job.inner_width) * 3, job.inner_height, to, stride);
    backend_.download(finish.rows, covered.rows.size(), 1, covered.rows.data(), covered.rows.size());
    backend_.download(finish.columns, covered.columns.size(), 1, covered.columns.data(), covered.columns.size());
    backend_.release(start);
    return covered;
  }

 private:
  /// Box in a tile whose sides are multiples of the pixels of the coarsest band.
  struct Block {
    int top, left, height, width;
  };

  /// Number of pixels.
  /// @param height Number of rows.
  /// @param width Number of columns.
  /// @return Height times width.
  static std::size_t area(int height, int width) {
    return static_cast<std::size_t>(height) * static_cast<std::size_t>(width);
  }

  /// Bring the rays, images and gains of a job to the memory of the backend.
  /// @param job The tile, its images and the settings.
  /// @return The images as the pixel functions need them.
  [[nodiscard]] std::vector<Placed> place(const TileJob& job) {
    std::vector<RayView> rays;
    for (const RayTable& table : job.rays) {
      RayView view = table.view();
      view.sx = backend_.upload(table.sx.data(), table.sx.size());
      view.cx = backend_.upload(table.cx.data(), table.cx.size());
      view.cy = backend_.upload(table.cy.data(), table.cy.size());
      view.sy = backend_.upload(table.sy.data(), table.sy.size());
      view.cz = backend_.upload(table.cz.data(), table.cz.size());
      if (view.depth != nullptr) view.depth = backend_.upload(table.depth.data(), table.depth.size());
      if (view.visible != nullptr) view.visible = backend_.upload(table.visible.data(), table.visible.size());
      rays.push_back(view);
    }
    const std::size_t blocks = area(job.gain_grid.height, job.gain_grid.width);
    std::vector<Placed> images;
    for (std::size_t k = 0; k < job.images.size(); ++k) {
      const TileImage& image = job.images[k];
      Placed placed{};
      placed.rays = rays[rays.size() == 1 ? 0 : k];
      placed.frame = image.frame;
      placed.pixels = image.pixels;
      placed.pixels.data = backend_.pixels(image.pixels);
      std::copy_n(image.gains, 3, placed.gains);
      if (image.block_gains != nullptr) placed.block_gains = backend_.upload(image.block_gains, blocks);
      placed.gain_grid = job.gain_grid;
      placed.canvas_top = job.top;
      placed.canvas_left = job.left;
      placed.top = image.top;
      placed.left = image.left;
      placed.tile_width = job.width;
      images.push_back(placed);
    }
    return images;
  }

  /// Multi-band blending, one image at a time. Returns the colors of the tile.
  /// @param job The tile, its images and the settings.
  /// @param images The images in the memory of the backend.
  /// @param total Gets the sum of the weights; needs zeros.
  /// @return First pixel of the tile.
  const Vec4* blend_bands(const TileJob& job, const std::vector<Placed>& images, float* total) {
    const bool by_seams = job.mode == BlendMode::seams;
    const int unit = 1 << (job.bands - 1);
    std::uint16_t* labels = nullptr;
    std::vector<Block> used;
    for (const TileImage& image : job.images) used.push_back({image.top, image.left, image.height, image.width});
    if (by_seams) {
      labels = choose_labels(job, images, total);
      if (!job.feathers_base) used = label_boxes(job, labels);
    } else {
      for (std::size_t k = 0; k < images.size(); ++k)
        backend_.run(job.images[k].height, job.images[k].width, AddWeight{images[k], total});
    }

    std::vector<Vec4*> bands;
    for (int l = 0; l < job.bands; ++l)
      bands.push_back(backend_.template zeros<Vec4>(area(job.height >> l, job.width >> l)));
    const int gap = 3 * unit;  // reach of a weight through the pyramid
    for (std::size_t k = 0; k < images.size(); ++k) {
      if (used[k].height <= 0) continue;
      const auto down = [&](int position) { return std::max(0, position - gap) / unit * unit; };
      const auto up = [&](int position, int limit) {
        return std::min(limit, (position + gap + unit - 1) / unit * unit);
      };
      Block box{};
      box.top = down(used[k].top);
      box.left = down(used[k].left);
      box.height = up(used[k].top + used[k].height, job.height) - box.top;
      box.width = up(used[k].left + used[k].width, job.width) - box.left;
      const auto before = backend_.mark();
      add_image(job, images[k], box, labels, static_cast<std::uint16_t>(k + 1), total, bands);
      backend_.release(before);
    }

    for (int l = job.bands - 1; l >= 0; --l) {
      Collapse collapse{bands[static_cast<std::size_t>(l)], job.width >> l, {}, by_seams};
      if (l + 1 < job.bands)
        collapse.next =
            doubler(job, bands[static_cast<std::size_t>(l) + 1], job.height >> (l + 1), job.width >> (l + 1));
      backend_.run(job.height >> l, job.width >> l, collapse);
    }
    return bands[0];
  }

  /// Decide for each pixel of the tile which image is shown: position in the job + 1, 0: none. `best` needs zeros.
  /// @param job The tile, its images and the settings.
  /// @param images The images in the memory of the backend.
  /// @param best Gets the share of the chosen label at each pixel.
  /// @return Labels of the tile, row by row.
  std::uint16_t* choose_labels(const TileJob& job, const std::vector<Placed>& images, float* best) {
    std::uint16_t* labels = backend_.template zeros<std::uint16_t>(area(job.height, job.width));
    const std::uint16_t* wanted = backend_.upload(job.labels, area(job.label_grid.height, job.label_grid.width));
    for (std::size_t k = 0; k < images.size(); ++k)
      backend_.run(job.images[k].height, job.images[k].width,
                   ChooseLabel{images[k], job.label_grid, wanted, job.images[k].number + 1,
                               static_cast<std::uint16_t>(k + 1), best, labels});
    return labels;
  }

  /// The part of the tile where each image is shown.
  /// @param job The tile, its images and the settings.
  /// @param labels Result of choose_labels().
  /// @return One box per image; its height is 0 if the image is not shown.
  std::vector<Block> label_boxes(const TileJob& job, const std::uint16_t* labels) {
    const auto before = backend_.mark();
    std::vector<std::uint8_t> rows(area(job.height, static_cast<int>(job.images.size())));
    std::vector<std::uint8_t> columns(area(job.width, static_cast<int>(job.images.size())));
    MarkLabels marks{labels, job.height, job.width, backend_.template zeros<std::uint8_t>(rows.size()),
                     backend_.template zeros<std::uint8_t>(columns.size())};
    backend_.run(job.height, job.width, marks);
    backend_.download(marks.rows, rows.size(), 1, rows.data(), rows.size());
    backend_.download(marks.columns, columns.size(), 1, columns.data(), columns.size());
    backend_.release(before);
    const auto range = [](const std::vector<std::uint8_t>& flags, std::size_t k, int length) {
      const auto first = flags.begin() + static_cast<std::ptrdiff_t>(k) * length;
      int low = 0;
      while (low < length && first[low] == 0) ++low;
      int high = length;
      while (high > low && first[high - 1] == 0) --high;
      return std::pair{low, high - low};
    };
    std::vector<Block> boxes;
    for (std::size_t k = 0; k < job.images.size(); ++k) {
      const auto [top, height] = range(rows, k, job.height);
      const auto [left, width] = range(columns, k, job.width);
      boxes.push_back({top, left, height, width});
    }
    return boxes;
  }

  /// Split an image into bands and add them to those of the tile. `box` is the part that is needed.
  /// @param job The tile, its images and the settings.
  /// @param image The image to add.
  /// @param box Part of the tile; its sides are multiples of the coarsest pixels.
  /// @param labels Labels of the tile, or null for smooth weights.
  /// @param label Label of this image.
  /// @param total Sum of the weights, for smooth weights.
  /// @param bands Bands of the tile, from fine to coarse.
  void add_image(const TileJob& job, Placed image, const Block& box, const std::uint16_t* labels, std::uint16_t label,
                 const float* total, const std::vector<Vec4*>& bands) {
    int height = box.height;
    int width = box.width;
    image.top = box.top;
    image.left = box.left;
    Vec4* colors = backend_.template take<Vec4>(area(height, width));
    Vec4* base = labels != nullptr && job.feathers_base ? backend_.template take<Vec4>(area(height, width)) : nullptr;
    backend_.run(height, width, Warp{image, labels, label, total, colors, base, width});
    for (int l = 0; l < job.bands; ++l) {
      AddBand band{};
      band.image = colors;
      band.width = width;
      band.tile_width = job.width >> l;
      band.to = bands[static_cast<std::size_t>(l)] + area(box.top >> l, band.tile_width) + (box.left >> l);
      if (l + 1 == job.bands) {
        band.base = base;
        backend_.run(height, width, band);
        break;
      }
      Vec4* next = halve(job, colors, height, width);
      band.next = doubler(job, next, height / 2, width / 2);
      backend_.run(height, width, band);
      if (base != nullptr) base = halve(job, base, height, width);
      colors = next;
      height /= 2;
      width /= 2;
    }
  }

  /// Smooth an image and halve its size, first the columns and then the rows.
  /// @param job The tile, its images and the settings.
  /// @param from Colors and weights of the image.
  /// @param height Rows of the image.
  /// @param width Columns of the image.
  /// @return The image of half the size.
  Vec4* halve(const TileJob& job, const Vec4* from, int height, int width) {
    const HalfKernel kernel = half_kernel(job);
    Vec4* result = backend_.template take<Vec4>(area(height / 2, width / 2));
    const auto before = backend_.mark();
    Vec4* narrow = backend_.template take<Vec4>(area(height, width / 2));
    if (kernel.count == 5) {
      backend_.run(height, width / 2, Halve<5, true>{from, narrow, height, width, kernel});
      backend_.run(height / 2, width / 2, Halve<5, false>{narrow, result, height, width / 2, kernel});
    } else {
      backend_.run(height, width / 2, Halve<0, true>{from, narrow, height, width, kernel});
      backend_.run(height / 2, width / 2, Halve<0, false>{narrow, result, height, width / 2, kernel});
    }
    backend_.release(before);
    return result;
  }

  /// Kernel of halve(): binomial, or a Gaussian if the job has a sigma.
  /// @param job The tile, its images and the settings.
  /// @return The weights and their positions.
  static HalfKernel half_kernel(const TileJob& job) {
    HalfKernel kernel{};
    if (job.sigma <= 0) {
      kernel.count = 5;
      kernel.first = -2;
      const float binomial[] = {1, 4, 6, 4, 1};
      for (int t = 0; t < 5; ++t) kernel.taps[t] = binomial[t] / 16;
      return kernel;
    }
    // Gaussian, followed by [1 3 3 1] / 8 to reduce the image
    const int radius = std::min(static_cast<int>(std::ceil(2 * job.sigma)), (HalfKernel::most - 4) / 2);
    std::vector<double> gaussian;
    double sum = 0;
    for (int t = -radius; t <= radius; ++t)
      sum += gaussian.emplace_back(std::exp(-0.5 * t * t / (static_cast<double>(job.sigma) * job.sigma)));
    kernel.count = 2 * radius + 4;
    kernel.first = -radius - 1;
    kernel.extends_weight = true;
    const double reduction[] = {0.125, 0.375, 0.375, 0.125};
    for (int t = 0; t <= 2 * radius; ++t)
      for (int k = 0; k < 4; ++k)
        kernel.taps[t + k] += static_cast<float>(gaussian[static_cast<std::size_t>(t)] / sum * reduction[k]);
    return kernel;
  }

  /// Interpolation that matches the kernel of halve().
  /// @param job The tile, its images and the settings.
  /// @param from Small image, or null.
  /// @param height Rows of the small image.
  /// @param width Columns of the small image.
  /// @return Function that gives the pixels of the enlarged image.
  static Doubler doubler(const TileJob& job, const Vec4* from, int height, int width) {
    if (job.sigma > 0) return {from, height, width, {0.25F, 0.75F, 0}, {0, 0.75F, 0.25F}};
    return {from, height, width, {0.125F, 0.75F, 0.125F}, {0, 0.5F, 0.5F}};
  }

  Backend& backend_;
};

}  // namespace autopanostitch

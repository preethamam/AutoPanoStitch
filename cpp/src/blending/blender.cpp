#include "autopanostitch/blender.h"

#include <tbb/parallel_for.h>
#include <tbb/task_arena.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <mutex>
#include <optional>
#include <thread>

#include "autopanostitch/projection.h"
#include "autopanostitch/seam_finder.h"
#include "blending/cpu_backend.h"
#include "blending/tile_blender.h"
#include "rendering/coverage.h"
#include "utils/stopwatch.h"

#ifdef AUTOPANOSTITCH_HAS_CUDA
#include "cuda/cuda_blender.h"
#endif

namespace autopanostitch {

/// The work for one panorama.
class Blender::Run {
 public:
  /// Prepares everything that all tiles share. The arguments are those of Blender::blend().
  /// @param blender Blender with the settings and the GPUs.
  /// @param images RGB images in the order of the cameras of the canvas.
  /// @param canvas Size of the panorama and its mapping to the images.
  /// @param coverage Part of the canvas that each image covers.
  /// @param gains One factor per image and color channel.
  /// @param log Gets the messages.
  Run(const Blender& blender, const std::vector<const Raster*>& images, const Canvas& canvas, const Coverage& coverage,
      const GainCompensator::Gains& gains, MessageLog& log)
      : options_{blender.options_},
        devices_{blender.devices_},
        images_{images},
        canvas_{canvas},
        coverage_{coverage},
        gains_{gains},
        log_{log} {
    prepare();
  }

  /// Blend all tiles, on the GPUs if possible and otherwise on the CPU.
  /// @return The canvas and the part with image pixels.
  Result blend() {
    result_.panorama = Raster{canvas_.size.height, canvas_.size.width, 3};
    if (!blend_on_gpus()) {
      plan_tiles(options_.tile_size > 0 ? options_.tile_size : cpu_side());
      next_ = 0;
      blend_on_cpu();
    }
    fill_gaps();
    return std::move(result_);
  }

 private:
  /// Choose the kind of blending, find the seams and set the margin that a tile needs.
  void prepare() {
    const BlendingSettings& settings = options_.blending;
    background_ = options_.panorama.canvas_color.value() == "white" ? 255 : 0;
    const std::string& method = settings.method;
    if (method == "linear") mode_ = BlendMode::linear;
    if (method == "none") mode_ = canvas_.shares_rays() ? BlendMode::last : BlendMode::heaviest;
    if (method != "multiband") return;
    const int most_bands =
        std::max(1, static_cast<int>(std::floor(std::log2(std::min(canvas_.size.height, canvas_.size.width)))));
    const Stopwatch time;
    seams_ = SeamFinder::create(settings.seam_finder, options_.gains)->find(images_, canvas_, coverage_, gains_);
    if (seams_) log_.add("Seams: {:.3f} seconds\n", time.seconds());
    if (seams_) {
      mode_ = BlendMode::seams;
      bands_ = std::min(settings.seam_bands.value(), most_bands);
    } else {
      mode_ = BlendMode::average;
      bands_ = std::min(settings.bands.value(), most_bands);
      sigma_ = settings.sigma;
    }
    unit_ = 1 << (bands_ - 1);
    // Pixels that the pyramid needs around a tile
    margin_ = (sigma_ > 0 ? 2 * static_cast<int>(std::ceil(2 * sigma_)) + 4 : 4) * unit_;
  }

  /// @return Side of the tiles for the CPU in pixels.
  [[nodiscard]] int cpu_side() const { return std::max(1024, 8 * margin_); }

  /// Tiles of similar size, aligned with the coarsest band.
  /// @param side Wanted side of a tile in pixels.
  void plan_tiles(int side) {
    const auto split = [this, side](int length) {
      const int most = std::max(std::max(side, 64) / unit_ * unit_, unit_);
      const int count = (length + most - 1) / most;
      const int step = ((length + count - 1) / count + unit_ - 1) / unit_ * unit_;
      std::vector<std::pair<int, int>> parts;
      for (int first = 0; first < length; first += step) parts.emplace_back(first, std::min(first + step, length) - 1);
      return parts;
    };
    tiles_.clear();
    const auto columns = split(canvas_.size.width);
    for (const auto& [top, bottom] : split(canvas_.size.height)) {
      for (const auto& [left, right] : columns) {
        const Box tile{top, bottom, left, right};
        const std::vector<Box> boxes = coverage_.boxes(tile);
        if (std::ranges::all_of(boxes, &Box::empty)) {
          empty_.push_back(tile);
        } else {
          tiles_.push_back(tile);
        }
      }
    }
  }

  /// Describe a tile with its margins and the images in it.
  /// @param tile Rows and columns of the tile on the canvas.
  /// @return Everything that a TileBlender needs.
  [[nodiscard]] TileJob job(const Box& tile) const {
    TileJob job;
    job.top = std::max(0, tile.top - margin_) / unit_ * unit_;
    job.left = std::max(0, tile.left - margin_) / unit_ * unit_;
    job.height = (std::min(tile.bottom + 1 + margin_, canvas_.size.height) + unit_ - 1) / unit_ * unit_ - job.top;
    job.width = (std::min(tile.right + 1 + margin_, canvas_.size.width) + unit_ - 1) / unit_ * unit_ - job.left;
    job.inner_top = tile.top - job.top;
    job.inner_left = tile.left - job.left;
    job.inner_height = tile.height();
    job.inner_width = tile.width();
    job.mode = mode_;
    job.bands = bands_;
    job.sigma = static_cast<float>(sigma_);
    job.feathers_base = options_.blending.seam_base.value() == "feather";
    job.background = background_;
    if (seams_) {
      job.label_grid = {seams_->height, seams_->width, static_cast<float>(seams_->step.x()),
                        static_cast<float>(seams_->step.y())};
      job.labels = seams_->labels.data();
      job.gain_grid = {seams_->block_height, seams_->block_width, static_cast<float>(seams_->block_step.x()),
                       static_cast<float>(seams_->block_step.y())};
    }

    std::vector<double> x(static_cast<std::size_t>(job.width));
    std::vector<double> y(static_cast<std::size_t>(job.height));
    for (std::size_t k = 0; k < x.size(); ++k) x[k] = job.left + static_cast<double>(k);
    for (std::size_t k = 0; k < y.size(); ++k) y[k] = job.top + static_cast<double>(k);
    const std::vector<Box> boxes =
        coverage_.boxes({job.top, job.top + job.height - 1, job.left, job.left + job.width - 1});
    for (std::size_t i = 0; i < boxes.size(); ++i) {
      if (boxes[i].empty()) continue;
      const auto number = static_cast<int>(i);
      TileImage& image = job.images.emplace_back();
      image.number = number;
      image.pixels = {images_[i]->row(0), images_[i]->height(), images_[i]->width(), 1.0F / 255};
      image.frame = canvas_.frame(number);
      std::ranges::copy(gains_[i], image.gains);
      if (seams_ && !seams_->block_gains.empty())
        image.block_gains = seams_->block_gains.data() + i * static_cast<std::size_t>(seams_->block_height) *
                                                             static_cast<std::size_t>(seams_->block_width);
      image.top = boxes[i].top - job.top;
      image.left = boxes[i].left - job.left;
      image.height = boxes[i].height();
      image.width = boxes[i].width();
      if (!canvas_.shares_rays() || job.rays.empty()) job.rays.push_back(canvas_.rays(number, x, y));
    }
    return job;
  }

  /// @param tile Rows and columns of the tile on the canvas.
  /// @return Address of the first pixel of a tile in the panorama.
  [[nodiscard]] std::uint8_t* target(const Box& tile) {
    return result_.panorama.row(tile.top) + static_cast<std::size_t>(tile.left) * 3;
  }

  /// Extend the limits of the image pixels.
  /// @param tile Rows and columns of the tile on the canvas.
  /// @param covered Rows and columns of the tile with image pixels.
  void add_covered(const Box& tile, const CoveredLines& covered) {
    const auto limits = [](const std::vector<std::uint8_t>& lines) {
      const auto first = std::ranges::find(lines, 1);
      if (first == lines.end()) return std::pair{0, -1};
      const auto last = std::find(lines.rbegin(), lines.rend(), 1);
      return std::pair{static_cast<int>(first - lines.begin()), static_cast<int>(lines.rend() - last) - 1};
    };
    const auto [top, bottom] = limits(covered.rows);
    const auto [left, right] = limits(covered.columns);
    if (bottom < 0) return;
    const std::scoped_lock lock{mutex_};
    const bool is_first = result_.top < 0;
    result_.top = is_first ? tile.top + top : std::min(result_.top, tile.top + top);
    result_.bottom = std::max(result_.bottom, tile.top + bottom);
    result_.left = is_first ? tile.left + left : std::min(result_.left, tile.left + left);
    result_.right = std::max(result_.right, tile.left + right);
  }

  /// Tiles without an image.
  void fill_gaps() {
    if (background_ == 0) return;  // a new image is black
    for (const Box& tile : empty_)
      for (int y = tile.top; y <= tile.bottom; ++y)
        std::fill_n(result_.panorama.row(y) + static_cast<std::size_t>(tile.left) * 3,
                    static_cast<std::size_t>(tile.width()) * 3, background_);
  }

  /// Blend a tile on the CPU.
  /// @param backend Memory of the calling thread.
  /// @param tile Rows and columns of the tile on the canvas.
  void blend_tile(CpuBackend& backend, const Box& tile) {
    add_covered(tile, TileBlender<CpuBackend>{backend}.blend(job(tile), target(tile), result_.panorama.stride()));
  }

  /// Blend all planned tiles on the CPU.
  void blend_on_cpu() {
    // Some tiles at a time; the other threads help inside of the tiles
    constexpr std::size_t most_at_once = 8;
    tbb::parallel_for(std::size_t{0}, std::min(tiles_.size(), most_at_once), [&](std::size_t) {
      CpuBackend backend;
      for (std::size_t t = next_++; t < tiles_.size(); t = next_++) blend_tile(backend, tiles_[t]);
    });
  }

#ifdef AUTOPANOSTITCH_HAS_CUDA
  /// Halve a tile until it fits into the memory; the smallest ones go to the CPU.
  /// @param blender Blender of the GPU.
  /// @param tile Rows and columns of the tile on the canvas.
  void blend_or_split(CudaBlender& blender, const Box& tile) {
    constexpr int smallest = 512;
    const TileJob work = job(tile);
    if (const std::optional<CoveredLines> covered = blender.blend(work, target(tile), result_.panorama.stride())) {
      add_covered(tile, *covered);
      return;
    }
    if (std::max(tile.height(), tile.width()) <= smallest) {
      log_.warn("Not enough free GPU memory; blending a tile on the CPU instead.");
      CpuBackend backend;
      blend_tile(backend, tile);
      return;
    }
    Box first = tile;
    Box second = tile;
    if (tile.height() >= tile.width()) {
      first.bottom = tile.top + (tile.height() + 1) / 2 - 1;
      second.top = first.bottom + 1;
    } else {
      first.right = tile.left + (tile.width() + 1) / 2 - 1;
      second.left = first.right + 1;
    }
    blend_or_split(blender, first);
    blend_or_split(blender, second);
  }

  /// False if there is no GPU or one of them fails.
  /// @return Whether all tiles are blended.
  bool blend_on_gpus() {
    constexpr double work_per_gpu = 1.5e8;  // image pixels that outweigh the start of another GPU
    if (devices_.empty()) return false;
    double work = coverage_.work({0, canvas_.size.height - 1, 0, canvas_.size.width - 1});
    const auto most = std::min(devices_.devices().size(), 1 + static_cast<std::size_t>(work / work_per_gpu));
    std::atomic<bool> is_done{true};
    std::once_flag is_planned;
    const auto run = [&](std::optional<std::size_t> device) {
      // While this thread waits for others it must not start work that waits for this GPU
      tbb::this_task_arena::isolate([&] {
        try {
          const DevicePool::Lease lease = device ? devices_.lease(*device) : devices_.lease();
          if (!lease.storage) lease.storage = std::make_shared<CudaBlender>(devices_.devices()[lease.device].index);
          CudaBlender& blender = *static_cast<CudaBlender*>(lease.storage.get());
          blender.start();
          std::call_once(is_planned, [&] { plan_tiles(gpu_side(blender.most_pixels(), most)); });
          for (std::size_t t = next_++; t < tiles_.size() && is_done; t = next_++) blend_or_split(blender, tiles_[t]);
          blender.finish();
        } catch (const std::exception& error) {
          if (is_done.exchange(false)) log_.warn("A GPU failed ({}); the CPU blends the panorama.", error.what());
        }
      });
    };
    if (most == 1) {
      run(std::nullopt);
    } else {
      std::vector<std::jthread> threads;
      for (std::size_t d = 0; d < most; ++d) threads.emplace_back(run, d);
    }
    if (!is_done) empty_.clear();
    return is_done;
  }

  /// Side of the tiles for the GPUs: as large as the memory allows, but enough tiles for all GPUs.
  /// @param most_pixels Tile pixels that fit into the memory of a GPU.
  /// @param gpus Number of GPUs that work together.
  /// @return Side in pixels.
  [[nodiscard]] int gpu_side(double most_pixels, std::size_t gpus) const {
    if (options_.tile_size > 0) return options_.tile_size;
    int side = std::clamp(static_cast<int>(std::sqrt(most_pixels)) - 2 * margin_, 512, 8192);
    if (gpus > 1) {  // enough tiles to share
      const double share =
          std::sqrt(static_cast<double>(canvas_.size.height) * canvas_.size.width / (4 * static_cast<double>(gpus)));
      side = std::min(side, std::max(2048, static_cast<int>(std::ceil(share))));
    }
    return side;
  }
#else
  /// A program without CUDA leaves everything to the CPU.
  /// @return Always false.
  bool blend_on_gpus() { return false; }
#endif

  const RenderOptions& options_;
  const DevicePool& devices_;
  const std::vector<const Raster*>& images_;
  const Canvas& canvas_;
  const Coverage& coverage_;
  const GainCompensator::Gains& gains_;
  MessageLog& log_;

  BlendMode mode_ = BlendMode::linear;
  std::uint8_t background_ = 0;
  int bands_ = 1;
  double sigma_ = 0;
  int unit_ = 1;
  int margin_ = 0;
  std::optional<Seams> seams_;

  std::vector<Box> tiles_;
  std::vector<Box> empty_;
  std::atomic<std::size_t> next_{0};
  std::mutex mutex_;
  Result result_;
};

Blender::Blender(const RenderOptions& options, const DevicePool& devices) : options_{options}, devices_{devices} {}

Blender::Result Blender::blend(const std::vector<const Raster*>& images, const Canvas& canvas, const Coverage& coverage,
                               const GainCompensator::Gains& gains, MessageLog& log) const {
  return Run{*this, images, canvas, coverage, gains, log}.blend();
}

}  // namespace autopanostitch

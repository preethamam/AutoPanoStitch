#include "blending/graph_cut_seam_finder.h"

#include <tbb/parallel_for.h>

#include <Eigen/SparseCholesky>
#include <algorithm>
#include <cmath>
#include <numeric>

#include "blending/grid_cut.h"
#include "images/image_resizer.h"
#include "rendering/coverage.h"
#include "utils/statistics.h"

namespace autopanostitch {
namespace {

constexpr int block_side = 32;  // reduced pixels

}  // namespace

std::unique_ptr<SeamFinder> SeamFinder::create(const std::string& name, const GainsSettings& settings) {
  if (name == "graphcut") return std::make_unique<GraphCutSeamFinder>(settings);
  return std::make_unique<NoSeamFinder>();
}

std::optional<Seams> NoSeamFinder::find(const std::vector<const Raster*>& /*images*/, const Canvas& /*canvas*/,
                                        const Coverage& /*coverage*/, const GainCompensator::Gains& /*gains*/) const {
  return std::nullopt;
}

GraphCutSeamFinder::GraphCutSeamFinder(const GainsSettings& settings)
    : uses_blocks_{settings.per_block}, sigma_n_{settings.sigma_n}, sigma_g_{settings.sigma_g} {}

std::optional<Seams> GraphCutSeamFinder::find(const std::vector<const Raster*>& images, const Canvas& canvas,
                                              const Coverage& coverage, const GainCompensator::Gains& gains) const {
  constexpr double image_pixels = 1e5;
  constexpr double most_canvas_pixels = 2e6;
  const int height = canvas.size.height;
  const int width = canvas.size.width;
  const std::vector<Box> boxes = coverage.boxes({0, height - 1, 0, width - 1});

  // Reduced canvas
  std::vector<double> footprints;
  const std::vector<double> all_footprints = coverage.footprints();
  for (std::size_t i = 0; i < boxes.size(); ++i)
    if (!boxes[i].empty()) footprints.push_back(all_footprints[i]);
  double scale = std::min(1.0, std::sqrt(most_canvas_pixels / (static_cast<double>(height) * width)));
  if (!footprints.empty())
    scale = std::min(scale, std::sqrt(image_pixels / std::max(Statistics::median(footprints), 1.0)));
  Seams seams;
  seams.height = std::max(1, static_cast<int>(std::lround(height * scale)));
  seams.width = std::max(1, static_cast<int>(std::lround(width * scale)));
  seams.step = {static_cast<double>(width) / seams.width, static_cast<double>(height) / seams.height};

  std::vector<CanvasLayer> layers(images.size());
  tbb::parallel_for(std::size_t{0}, images.size(), [&](std::size_t i) {
    if (boxes[i].empty()) return;
    const Box box{std::max(0, static_cast<int>((boxes[i].top + 1) / seams.step.y()) - 1),
                  std::min(seams.height - 1, static_cast<int>(std::ceil((boxes[i].bottom + 1) / seams.step.y()))),
                  std::max(0, static_cast<int>((boxes[i].left + 1) / seams.step.x()) - 1),
                  std::min(seams.width - 1, static_cast<int>(std::ceil((boxes[i].right + 1) / seams.step.x())))};
    std::vector<double> x;
    std::vector<double> y;
    for (int k = box.left; k <= box.right; ++k) x.push_back((k + 0.5) * seams.step.x() - 0.5);
    for (int k = box.top; k <= box.bottom; ++k) y.push_back((k + 0.5) * seams.step.y() - 0.5);
    const Raster& image = *images[i];
    const auto index = static_cast<int>(i);
    if (scale < 0.75) {  // reduce the image first to avoid aliasing
      const int h = std::max(2, static_cast<int>(std::lround(image.height() * scale)));
      const int w = std::max(2, static_cast<int>(std::lround(image.width() * scale)));
      const std::vector<float> reduced = ImageResizer::reduce_smoothly(image, h, w);
      layers[i] = CanvasLayer::draw(PixelView<float>{reduced.data(), h, w}, canvas, index, box, x, y, gains[i], true);
    } else {
      const PixelView<std::uint8_t> view{image.row(0), image.height(), image.width(), 1.0F / 255};
      layers[i] = CanvasLayer::draw(view, canvas, index, box, x, y, gains[i], true);
    }
  });

  if (uses_blocks_) {
    find_block_gains(layers, seams);
    const std::size_t blocks =
        static_cast<std::size_t>(seams.block_height) * static_cast<std::size_t>(seams.block_width);
    tbb::parallel_for(std::size_t{0}, layers.size(), [&](std::size_t i) {
      if (!layers[i].empty()) apply_block_gains(layers[i], seams, seams.block_gains.data() + i * blocks);
    });
  }
  cut(layers, seams);
  return seams;
}

void GraphCutSeamFinder::find_block_gains(const std::vector<CanvasLayer>& layers, Seams& seams) const {
  seams.block_height = (seams.height + block_side - 1) / block_side;
  seams.block_width = (seams.width + block_side - 1) / block_side;
  seams.block_step = block_side * seams.step;
  const std::size_t blocks = static_cast<std::size_t>(seams.block_height) * static_cast<std::size_t>(seams.block_width);
  const std::size_t count = layers.size();

  // Common pixels and brightness of each block, for each image pair
  struct Term {
    std::size_t p, q;  // unknowns
    double pixels, first, second;
  };
  std::vector<std::vector<Term>> terms(count);
  tbb::parallel_for(std::size_t{0}, count, [&](std::size_t i) {
    const auto brightness = [](const Color& color) { return (color.r + color.g + color.b) * 85.0F; };  // 255 / 3
    for (std::size_t j = i + 1; j < count; ++j) {
      const Box common = CanvasLayer::common(layers[i], layers[j]);
      if (common.empty()) continue;
      for (int block_y = common.top / block_side; block_y <= common.bottom / block_side; ++block_y) {
        for (int block_x = common.left / block_side; block_x <= common.right / block_side; ++block_x) {
          Term term{};
          const int left = std::max(common.left, block_x * block_side);
          const int right = std::min(common.right, block_x * block_side + block_side - 1);
          for (int row = std::max(common.top, block_y * block_side);
               row <= std::min(common.bottom, block_y * block_side + block_side - 1); ++row) {
            std::size_t a = layers[i].at(row, left);
            std::size_t b = layers[j].at(row, left);
            for (int column = left; column <= right; ++column, ++a, ++b) {
              if ((layers[i].mask[a] & layers[j].mask[b]) == 0) continue;
              ++term.pixels;
              term.first += brightness(layers[i].colors[a]);
              term.second += brightness(layers[j].colors[b]);
            }
          }
          if (term.pixels == 0) continue;
          const std::size_t block = static_cast<std::size_t>(block_y) * static_cast<std::size_t>(seams.block_width) +
                                    static_cast<std::size_t>(block_x);
          term.p = i * blocks + block;
          term.q = j * blocks + block;
          term.first /= term.pixels;
          term.second /= term.pixels;
          terms[i].push_back(term);
        }
      }
    }
  });

  // Linear system of the blocks with an overlap; the others keep the gain 1
  std::vector<int> unknown(blocks * count, -1);
  int unknowns = 0;
  for (const auto& list : terms)
    for (const Term& term : list)
      for (const std::size_t block : {term.p, term.q})
        if (unknown[block] < 0) unknown[block] = unknowns++;
  std::vector<double> solution(blocks * count, 1);
  if (unknowns > 0) {
    std::vector<Eigen::Triplet<double>> entries;
    Eigen::VectorXd right = Eigen::VectorXd::Zero(unknowns);
    for (const auto& list : terms) {
      for (const Term& term : list) {
        const double data = term.pixels / (sigma_n_ * sigma_n_);
        const double prior = term.pixels / (sigma_g_ * sigma_g_);
        const int p = unknown[term.p];
        const int q = unknown[term.q];
        entries.emplace_back(p, p, data * term.first * term.first + prior);
        entries.emplace_back(q, q, data * term.second * term.second + prior);
        entries.emplace_back(std::max(p, q), std::min(p, q), -data * term.first * term.second);
        right[p] += prior;
        right[q] += prior;
      }
    }
    Eigen::SparseMatrix<double> system(unknowns, unknowns);
    system.setFromTriplets(entries.begin(), entries.end());
    const Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> solver{system};
    const Eigen::VectorXd found = solver.solve(right);
    for (std::size_t block = 0; block < unknown.size(); ++block)
      if (unknown[block] >= 0) solution[block] = found[unknown[block]];
  }

  seams.block_gains.assign(blocks * count, 1);
  tbb::parallel_for(std::size_t{0}, count, [&](std::size_t i) {
    if (!layers[i].empty())
      smooth_block_gains(layers[i], seams, solution.data() + i * blocks, seams.block_gains.data() + i * blocks);
  });
}

void GraphCutSeamFinder::smooth_block_gains(const CanvasLayer& layer, const Seams& seams, const double* solution,
                                            float* map) const {
  const auto h = static_cast<std::size_t>(seams.block_height);
  const auto w = static_cast<std::size_t>(seams.block_width);
  // Only the blocks that the image covers count
  std::vector<double> known(h * w, 0);
  std::size_t at = 0;
  for (int row = layer.box.top; row <= layer.box.bottom; ++row)
    for (int column = layer.box.left; column <= layer.box.right; ++column, ++at)
      if (layer.mask[at] != 0)
        known[static_cast<std::size_t>(row / block_side) * w + static_cast<std::size_t>(column / block_side)] = 1;
  std::vector<double> gains(h * w);
  for (std::size_t k = 0; k < gains.size(); ++k) gains[k] = solution[k] * known[k];

  const auto smooth = [&](std::vector<double>& values) {  // [1 2 1] / 4 in both directions
    std::vector<double> between(values.size());
    for (std::size_t y = 0; y < h; ++y)
      for (std::size_t x = 0; x < w; ++x)
        between[y * w + x] =
            (2 * values[y * w + x] + (x > 0 ? values[y * w + x - 1] : 0) + (x + 1 < w ? values[y * w + x + 1] : 0)) / 4;
    for (std::size_t y = 0; y < h; ++y)
      for (std::size_t x = 0; x < w; ++x)
        values[y * w + x] = (2 * between[y * w + x] + (y > 0 ? between[(y - 1) * w + x] : 0) +
                             (y + 1 < h ? between[(y + 1) * w + x] : 0)) /
                            4;
  };
  for (int pass = 0; pass < 2; ++pass) {
    smooth(gains);
    smooth(known);
  }
  for (std::size_t k = 0; k < gains.size(); ++k)
    if (known[k] > 1e-6) map[k] = static_cast<float>(gains[k] / known[k]);
}

void GraphCutSeamFinder::apply_block_gains(CanvasLayer& layer, const Seams& seams, const float* map) {
  const GridMap grid{seams.block_height, seams.block_width, block_side, block_side};
  std::size_t at = 0;
  for (int row = layer.box.top; row <= layer.box.bottom; ++row) {
    for (int column = layer.box.left; column <= layer.box.right; ++column, ++at) {
      const float gain = grid.sample(map, column, row);
      Color& color = layer.colors[at];
      color = {color.r * gain, color.g * gain, color.b * gain};
    }
  }
}

std::vector<std::size_t> GraphCutSeamFinder::from_left_to_right(const std::vector<CanvasLayer>& layers) {
  std::vector<double> center(layers.size());
  std::vector<std::size_t> order;
  for (std::size_t i = 0; i < layers.size(); ++i) {
    const CanvasLayer& layer = layers[i];
    if (layer.empty()) continue;
    order.push_back(i);
    std::vector<std::size_t> columns(static_cast<std::size_t>(layer.box.width()), 0);
    for (std::size_t k = 0; k < layer.mask.size(); ++k) columns[k % columns.size()] += layer.mask[k];
    const std::size_t pixels = std::accumulate(columns.begin(), columns.end(), std::size_t{0});
    std::size_t before = 0;
    std::size_t column = 0;
    while (column + 1 < columns.size() && 2 * (before + columns[column]) < pixels) before += columns[column++];
    center[i] = static_cast<double>(column) + layer.box.left;
  }
  std::ranges::stable_sort(order, {}, [&](std::size_t i) { return center[i]; });
  return order;
}

void GraphCutSeamFinder::cut(const std::vector<CanvasLayer>& layers, Seams& seams) {
  const auto width = static_cast<std::size_t>(seams.width);
  seams.labels.assign(static_cast<std::size_t>(seams.height) * width, 0);
  std::vector<Color> placed(seams.labels.size());  // colors of the images placed so far
  for (const std::size_t i : from_left_to_right(layers)) {
    const CanvasLayer& layer = layers[i];
    Overlap overlap{layer.box.height(), layer.box.width(), {}, {}, {}, {}};
    const std::size_t pixels = layer.mask.size();
    std::vector<std::size_t> canvas_index;  // of each pixel of the layer
    canvas_index.reserve(pixels);
    for (int row = layer.box.top; row <= layer.box.bottom; ++row)
      for (int column = layer.box.left; column <= layer.box.right; ++column)
        canvas_index.push_back(static_cast<std::size_t>(row) * width + static_cast<std::size_t>(column));
    Mask take(pixels);
    Mask only_old(pixels);
    overlap.area.resize(pixels);
    overlap.cost.resize(pixels);
    for (std::size_t k = 0; k < pixels; ++k) {
      const std::size_t at = canvas_index[k];
      const bool has_old = seams.labels[at] > 0;
      const bool has_new = layer.mask[k] != 0;
      take[k] = has_new && !has_old ? 1 : 0;
      only_old[k] = has_old && !has_new ? 1 : 0;
      overlap.area[k] = has_old && has_new ? 1 : 0;
      if (overlap.area[k] == 0) continue;
      const Color& a = layer.colors[k];
      const Color& b = placed[at];
      overlap.cost[k] =
          255 * std::sqrt((a.r - b.r) * (a.r - b.r) + (a.g - b.g) * (a.g - b.g) + (a.b - b.b) * (a.b - b.b));
    }
    // Overlap pixels next to an area that only one side covers stay with it
    overlap.from_new = dilate(take, overlap.height, overlap.width, 1);
    overlap.from_old = dilate(only_old, overlap.height, overlap.width, 1);
    for (std::size_t k = 0; k < pixels; ++k) {
      overlap.from_new[k] &= overlap.area[k];
      overlap.from_old[k] = overlap.from_old[k] & overlap.area[k] & (overlap.from_new[k] ^ 1);
    }
    if (any(overlap.from_new)) {
      if (any(overlap.from_old)) {
        const Mask side = cut_near_coarse_seam(std::move(overlap));
        for (std::size_t k = 0; k < pixels; ++k) take[k] |= side[k];
      } else {
        take = layer.mask;  // the new image covers everything placed here
      }
    }
    for (std::size_t k = 0; k < pixels; ++k) {
      if (take[k] == 0) continue;
      seams.labels[canvas_index[k]] = static_cast<std::uint16_t>(i + 1);
      placed[canvas_index[k]] = layer.colors[k];
    }
  }
}

GraphCutSeamFinder::Mask GraphCutSeamFinder::cut_near_coarse_seam(Overlap overlap) {
  constexpr int reduction = 3;
  constexpr int reach = 3 * reduction;  // half width of the band around the coarse seam
  constexpr std::ptrdiff_t large = 5000;
  const std::size_t pixels = overlap.area.size();
  if (std::ranges::count(overlap.area, 1) <= large) return minimum_cut(overlap);

  Overlap coarse{
      (overlap.height + reduction - 1) / reduction, (overlap.width + reduction - 1) / reduction, {}, {}, {}, {}};
  const std::size_t blocks = static_cast<std::size_t>(coarse.height) * static_cast<std::size_t>(coarse.width);
  coarse.cost.resize(blocks);
  coarse.area.resize(blocks);
  coarse.from_new.resize(blocks);
  coarse.from_old.resize(blocks);
  std::vector<std::size_t> block_of;  // block of each pixel
  block_of.reserve(pixels);
  for (int row = 0; row < overlap.height; ++row)
    for (int column = 0; column < overlap.width; ++column)
      block_of.push_back(static_cast<std::size_t>(row / reduction * coarse.width + column / reduction));
  std::vector<int> count(blocks);
  for (std::size_t k = 0; k < pixels; ++k) {
    if (overlap.area[k] == 0) continue;
    const std::size_t block = block_of[k];
    ++count[block];
    coarse.cost[block] += overlap.cost[k];
    coarse.area[block] = 1;
    coarse.from_new[block] |= overlap.from_new[k];
    coarse.from_old[block] |= overlap.from_old[k];
  }
  for (std::size_t block = 0; block < blocks; ++block) {
    if (count[block] > 0) coarse.cost[block] /= static_cast<float>(count[block]);
    if ((coarse.from_new[block] & coarse.from_old[block]) != 0) coarse.from_new[block] = coarse.from_old[block] = 0;
  }
  if (!any(coarse.from_new) || !any(coarse.from_old)) return minimum_cut(overlap);
  const Mask coarse_side = minimum_cut(coarse);

  Mask side(pixels);
  Mask other(pixels);
  for (std::size_t k = 0; k < pixels; ++k) {
    side[k] = coarse_side[block_of[k]] & overlap.area[k];
    other[k] = overlap.area[k] & (side[k] ^ 1);
  }
  // Pixels near the coarse seam stay open, the others keep their side
  Mask open = dilate(side, overlap.height, overlap.width, reach);
  const Mask near_other = dilate(other, overlap.height, overlap.width, reach);
  for (std::size_t k = 0; k < pixels; ++k) open[k] = open[k] & near_other[k] & overlap.area[k];
  Mask fine = dilate(open, overlap.height, overlap.width, 1);
  for (std::size_t k = 0; k < pixels; ++k) {
    fine[k] &= overlap.area[k];
    const std::uint8_t is_edge = fine[k] & (open[k] ^ 1);
    overlap.from_new[k] = (overlap.from_new[k] & fine[k]) | (is_edge & side[k]);
    overlap.from_old[k] = ((overlap.from_old[k] & fine[k]) | (is_edge & other[k])) & (overlap.from_new[k] ^ 1);
  }
  if (!any(overlap.from_new) || !any(overlap.from_old)) return side;
  overlap.area = fine;
  const Mask fine_side = minimum_cut(overlap);
  for (std::size_t k = 0; k < pixels; ++k) side[k] = (side[k] & (fine[k] ^ 1)) | fine_side[k];
  return side;
}

GraphCutSeamFinder::Mask GraphCutSeamFinder::minimum_cut(const Overlap& overlap) {
  constexpr float units = 16;  // the costs are whole numbers
  GridCut cut{overlap.height, overlap.width};
  const auto cost = [&](std::size_t a, std::size_t b) {
    // + 1 favors short seams in flat areas
    return static_cast<int>(std::lround(units * (overlap.cost[a] + overlap.cost[b] + 1)));
  };
  const auto width = static_cast<std::size_t>(overlap.width);
  const std::size_t pixels = overlap.area.size();
  for (std::size_t k = 0; k < pixels; ++k) {
    if (overlap.area[k] == 0) continue;
    const int pixel = static_cast<int>(k);
    if (k % width + 1 < width && overlap.area[k + 1] != 0) cut.connect_right(pixel, cost(k, k + 1));
    if (k + width < pixels && overlap.area[k + width] != 0) cut.connect_down(pixel, cost(k, k + width));
    if (overlap.from_new[k] != 0) cut.fix(pixel, true);
    if (overlap.from_old[k] != 0) cut.fix(pixel, false);
  }
  cut.solve();
  Mask side(pixels);
  for (std::size_t k = 0; k < pixels; ++k) side[k] = overlap.area[k] != 0 && cut.is_first(static_cast<int>(k)) ? 1 : 0;
  return side;
}

GraphCutSeamFinder::Mask GraphCutSeamFinder::dilate(const Mask& mask, int height, int width, int reach) {
  // Along the rows, then along the columns; `left` counts the pixels that are still in reach
  const auto columns = static_cast<std::size_t>(width);
  Mask rows(mask.size());
  Mask result(mask.size());
  for (std::size_t first = 0; first < mask.size(); first += columns) {
    int left = 0;
    for (std::size_t x = 0; x < columns; ++x) {
      left = mask[first + x] != 0 ? reach + 1 : left - 1;
      if (left > 0) rows[first + x] = 1;
    }
    left = 0;
    for (std::size_t x = columns; x-- > 0;) {
      left = mask[first + x] != 0 ? reach + 1 : left - 1;
      if (left > 0) rows[first + x] = 1;
    }
  }
  for (int y = 0; y < height; ++y) {
    std::uint8_t* to = result.data() + static_cast<std::size_t>(y) * columns;
    for (int near = std::max(0, y - reach); near <= std::min(height - 1, y + reach); ++near) {
      const std::uint8_t* from = rows.data() + static_cast<std::size_t>(near) * columns;
      for (std::size_t x = 0; x < columns; ++x) to[x] |= from[x];
    }
  }
  return result;
}

bool GraphCutSeamFinder::any(const Mask& mask) noexcept {
  return std::ranges::any_of(mask, [](std::uint8_t value) { return value != 0; });
}

}  // namespace autopanostitch

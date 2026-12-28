#pragma once

// Calculations for the pixels of a tile, for the CPU and the GPU.

#include "blending/tile_job.h"
#include "rendering/pixel_functions.h"

#if !defined(__CUDACC__) && (defined(__SSE2__) || defined(_M_X64))
#include <emmintrin.h>
#define AUTOPANOSTITCH_SSE
#endif
#ifndef __CUDACC__
#include <atomic>
#endif

namespace autopanostitch {

// The types differ between the compilers of the CPU and the GPU, so they need two names
#ifdef __CUDACC__
inline namespace gpu {
#else
inline namespace cpu {
#endif

/// A color and its weight.
struct alignas(16) Vec4 {
#ifdef AUTOPANOSTITCH_SSE
  __m128 v;

  /// Color with a weight.
  /// @param r Red, 0 ... 1.
  /// @param g Green, 0 ... 1.
  /// @param b Blue, 0 ... 1.
  /// @param w Weight.
  /// @return The four values together.
  static AUTOPANOSTITCH_PIXEL Vec4 of(float r, float g, float b, float w) { return {_mm_setr_ps(r, g, b, w)}; }
  /// Black without weight.
  /// @return Four zeros.
  static AUTOPANOSTITCH_PIXEL Vec4 zero() { return {_mm_setzero_ps()}; }
  /// @return The weight alone.
  [[nodiscard]] AUTOPANOSTITCH_PIXEL float weight() const { return _mm_cvtss_f32(_mm_shuffle_ps(v, v, 0xFF)); }
  /// The same color with another weight.
  /// @param w New weight.
  /// @return The changed copy.
  [[nodiscard]] AUTOPANOSTITCH_PIXEL Vec4 with_weight(float w) const {
    const __m128 high = _mm_shuffle_ps(v, _mm_set1_ps(w), _MM_SHUFFLE(0, 0, 2, 2));  // b b w w
    return {_mm_shuffle_ps(v, high, _MM_SHUFFLE(2, 0, 1, 0))};
  }
  /// @return The color alone.
  [[nodiscard]] AUTOPANOSTITCH_PIXEL Color color() const {
    return {_mm_cvtss_f32(v), _mm_cvtss_f32(_mm_shuffle_ps(v, v, 0x55)), _mm_cvtss_f32(_mm_shuffle_ps(v, v, 0xAA))};
  }
  /// Sum of the colors and of the weights.
  /// @param a First color.
  /// @param b Second color.
  /// @return The sum.
  friend AUTOPANOSTITCH_PIXEL Vec4 operator+(Vec4 a, Vec4 b) { return {_mm_add_ps(a.v, b.v)}; }
  /// Difference of the colors and of the weights.
  /// @param a First color.
  /// @param b Second color.
  /// @return The difference.
  friend AUTOPANOSTITCH_PIXEL Vec4 operator-(Vec4 a, Vec4 b) { return {_mm_sub_ps(a.v, b.v)}; }
  /// Multiplies the color and the weight.
  /// @param a Factor.
  /// @param b Color with a weight.
  /// @return The product.
  friend AUTOPANOSTITCH_PIXEL Vec4 operator*(float a, Vec4 b) { return {_mm_mul_ps(_mm_set1_ps(a), b.v)}; }
#else
  float r, g, b, w;  ///< without SSE: the same functions as above

  static AUTOPANOSTITCH_PIXEL Vec4 of(float r, float g, float b, float w) { return {r, g, b, w}; }
  static AUTOPANOSTITCH_PIXEL Vec4 zero() { return {0, 0, 0, 0}; }
  [[nodiscard]] AUTOPANOSTITCH_PIXEL float weight() const { return w; }
  [[nodiscard]] AUTOPANOSTITCH_PIXEL Vec4 with_weight(float weight) const { return {r, g, b, weight}; }
  [[nodiscard]] AUTOPANOSTITCH_PIXEL Color color() const { return {r, g, b}; }
  friend AUTOPANOSTITCH_PIXEL Vec4 operator+(Vec4 a, Vec4 b) { return {a.r + b.r, a.g + b.g, a.b + b.b, a.w + b.w}; }
  friend AUTOPANOSTITCH_PIXEL Vec4 operator-(Vec4 a, Vec4 b) { return {a.r - b.r, a.g - b.g, a.b - b.b, a.w - b.w}; }
  friend AUTOPANOSTITCH_PIXEL Vec4 operator*(float a, Vec4 b) { return {a * b.r, a * b.g, a * b.b, a * b.w}; }
#endif
};

/// Set a flag that several threads may set at the same time.
/// @param flag Address of the flag.
AUTOPANOSTITCH_PIXEL void set_flag(std::uint8_t* flag) {
#ifdef __CUDACC__
  *flag = 1;
#else
  std::atomic_ref<std::uint8_t>{*flag}.store(1, std::memory_order_relaxed);
#endif
}

/// An image of the tile, seen from the pixels of its box.
struct Placed {
  RayView rays;
  ImageFrame frame;
  PixelView<std::uint8_t> pixels;
  float gains[3];
  const float* block_gains;
  GridMap gain_grid;
  int canvas_top, canvas_left;  // of the tile
  int top, left;                // of the box in the tile
  int tile_width;

  /// Position of a pixel of the box in the memory of the tile.
  /// @param x Column, from the left side of the box.
  /// @param y Row, from the top of the box.
  /// @return Row times the width of the tile, plus the column.
  [[nodiscard]] AUTOPANOSTITCH_PIXEL std::size_t index(int x, int y) const {
    return static_cast<std::size_t>(top + y) * static_cast<std::size_t>(tile_width) +
           static_cast<std::size_t>(left + x);
  }
  /// Position of a pixel of the box in the image, and its weight.
  /// @param x Column, from the left side of the box.
  /// @param y Row, from the top of the box.
  /// @return Position and weight; the weight is 0 outside of the image.
  [[nodiscard]] AUTOPANOSTITCH_PIXEL ProjectedPixel project(int x, int y) const {
    return PixelFunctions::project(rays, frame, left + x, top + y);
  }
  /// Color of the image at a projected pixel, with its gains.
  /// @param at Position from project().
  /// @param x Column, from the left side of the box.
  /// @param y Row, from the top of the box.
  /// @param weight Weight for the result.
  /// @return The color with this weight.
  [[nodiscard]] AUTOPANOSTITCH_PIXEL Vec4 color(const ProjectedPixel& at, int x, int y, float weight) const {
    const Color c = PixelFunctions::sample(pixels, frame, at.u, at.v);
    const float gain =
        block_gains == nullptr ? 1.0F : gain_grid.sample(block_gains, canvas_left + left + x, canvas_top + top + y);
    return Vec4::of(c.r * gains[0] * gain, c.g * gains[1] * gain, c.b * gains[2] * gain, weight);
  }
};

/// Sum of the weights.
struct AddWeight {
  Placed image;
  float* total;

  /// Adds the weight of one pixel.
  /// @param x Column, from the left side of the box.
  /// @param y Row, from the top of the box.
  AUTOPANOSTITCH_PIXEL void operator()(int x, int y) const { total[image.index(x, y)] += image.project(x, y).weight; }
};

/// The image with the largest share of its label is shown.
struct ChooseLabel {
  Placed image;
  GridMap grid;
  const std::uint16_t* wanted;
  int number;            // in `wanted`
  std::uint16_t result;  // in `labels`
  float* best;
  std::uint16_t* labels;

  /// Shows the image at a pixel if it is better than those before.
  /// @param x Column, from the left side of the box.
  /// @param y Row, from the top of the box.
  AUTOPANOSTITCH_PIXEL void operator()(int x, int y) const {
    const float weight = image.project(x, y).weight;
    if (weight <= 0) return;
    const std::size_t at = image.index(x, y);
    const float score =
        grid.share(wanted, number, image.canvas_left + image.left + x, image.canvas_top + image.top + y) +
        1e-3F * weight;
    if (score <= best[at]) return;
    best[at] = score;
    labels[at] = result;
  }
};

/// Rows and columns that each label uses.
struct MarkLabels {
  const std::uint16_t* labels;
  int height, width;
  std::uint8_t* rows;     // height values per label
  std::uint8_t* columns;  // width values per label

  /// Marks the row and the column of one pixel.
  /// @param x Column of the tile.
  /// @param y Row of the tile.
  AUTOPANOSTITCH_PIXEL void operator()(int x, int y) const {
    const int label =
        labels[static_cast<std::size_t>(y) * static_cast<std::size_t>(width) + static_cast<std::size_t>(x)];
    if (label == 0) return;
    set_flag(rows + static_cast<std::size_t>(label - 1) * static_cast<std::size_t>(height) + y);
    set_flag(columns + static_cast<std::size_t>(label - 1) * static_cast<std::size_t>(width) + x);
  }
};

/// Color and weight of an image for the bands.
struct Warp {
  Placed image;
  const std::uint16_t* labels;  // null: weights divided by their sum
  std::uint16_t label;
  const float* total;
  Vec4* to;
  Vec4* base;  // smooth weights, or null
  int width;

  /// Writes one pixel.
  /// @param x Column, from the left side of the box.
  /// @param y Row, from the top of the box.
  AUTOPANOSTITCH_PIXEL void operator()(int x, int y) const {
    const ProjectedPixel at = image.project(x, y);
    const std::size_t tile = image.index(x, y);
    const std::size_t k = static_cast<std::size_t>(y) * static_cast<std::size_t>(width) + static_cast<std::size_t>(x);
    const bool by_seams = labels != nullptr;
    const float weight =
        by_seams ? (labels[tile] == label ? 1.0F : 0.0F) : at.weight / PixelFunctions::larger(total[tile], 1e-8F);
    if (!by_seams && at.weight <= 0) {
      to[k] = Vec4::zero();  // black outside of the image, as without seams the weight is small there
    } else {
      to[k] = image.color(at, x, y, weight);
    }
    if (base != nullptr) base[k] = Vec4::of(0, 0, 0, at.weight);
  }
};

/// Images on top of each other, or their weighted sum.
struct Overlay {
  Placed image;
  BlendMode mode;
  Vec4* to;

  /// Adds or places one pixel.
  /// @param x Column, from the left side of the box.
  /// @param y Row, from the top of the box.
  AUTOPANOSTITCH_PIXEL void operator()(int x, int y) const {
    const ProjectedPixel at = image.project(x, y);
    if (at.weight <= 0) return;
    Vec4& target = to[image.index(x, y)];
    if (mode == BlendMode::heaviest && at.weight <= target.weight()) return;
    const Vec4 color = image.color(at, x, y, 1);
    target = mode == BlendMode::linear ? target + at.weight * color : color.with_weight(at.weight);
  }
};

/// Kernel that halves an image along one direction.
struct HalfKernel {
  static constexpr int most = 64;
  float taps[most];
  int count;
  int first;            // position of the first tap relative to twice the output position
  bool extends_weight;  // the weights continue outside; otherwise they are 0 there
};

/// Half as many columns (or rows). `Count` is the number of taps, 0: from the kernel.
template <int Count, bool AlongRows>
struct Halve {
  const Vec4* from;
  Vec4* to;
  int height, width;  // of the input
  HalfKernel kernel;

  /// Writes one pixel of the smaller image.
  /// @param x Column of the smaller image.
  /// @param y Row of the smaller image.
  AUTOPANOSTITCH_PIXEL void operator()(int x, int y) const {
    const int count = Count > 0 ? Count : kernel.count;
    const int last = (AlongRows ? width : height) - 1;
    const int start = 2 * (AlongRows ? x : y) + kernel.first;
    const std::size_t step = AlongRows ? 1 : static_cast<std::size_t>(width);
    const Vec4* line = AlongRows ? from + static_cast<std::size_t>(y) * static_cast<std::size_t>(width) : from + x;
    Vec4 sum = Vec4::zero();
    for (int t = 0; t < count; ++t) {
      const int at = start + t;
      const int inside = PixelFunctions::clamp(at, 0, last);
      Vec4 value = line[static_cast<std::size_t>(inside) * step];
      if (at != inside && !kernel.extends_weight) value = value.with_weight(0);
      sum = sum + kernel.taps[t] * value;
    }
    to[static_cast<std::size_t>(y) * static_cast<std::size_t>(AlongRows ? width / 2 : width) +
       static_cast<std::size_t>(x)] = sum;
  }
};

/// Enlarges an image by 2.
struct Doubler {
  const Vec4* from;
  int height, width;  // of the small image
  float even[3];      // weights of the samples before, at and after the position
  float odd[3];

  /// One pixel of the enlarged image.
  /// @param x Column of the enlarged image.
  /// @param y Row of the enlarged image.
  /// @return Interpolated color and weight.
  [[nodiscard]] AUTOPANOSTITCH_PIXEL Vec4 operator()(int x, int y) const {
    const int j = x / 2;
    const int i = y / 2;
    const float* a = x % 2 == 0 ? even : odd;
    const float* b = y % 2 == 0 ? even : odd;
    const Vec4* row[3] = {
        from + static_cast<std::size_t>(PixelFunctions::larger(i - 1, 0)) * static_cast<std::size_t>(width),
        from + static_cast<std::size_t>(i) * static_cast<std::size_t>(width),
        from + static_cast<std::size_t>(PixelFunctions::smaller(i + 1, height - 1)) * static_cast<std::size_t>(width)};
    const int before = PixelFunctions::larger(j - 1, 0);
    const int after = PixelFunctions::smaller(j + 1, width - 1);
    Vec4 sum = Vec4::zero();
    for (int k = 0; k < 3; ++k) {
      if (b[k] == 0) continue;
      sum = sum + b[k] * (a[0] * row[k][before] + a[1] * row[k][j] + a[2] * row[k][after]);
    }
    return sum;
  }
};

/// Adds a band of an image to the band of the tile: the difference to the next band, or for
/// the last band the image itself.
struct AddBand {
  const Vec4* image;
  int width;
  Doubler next;      // without an image for the last band
  const Vec4* base;  // other weights for the last band, or null
  Vec4* to;          // first pixel of the box in the tile
  int tile_width;

  /// Adds one pixel of the band.
  /// @param x Column, from the left side of the box.
  /// @param y Row, from the top of the box.
  AUTOPANOSTITCH_PIXEL void operator()(int x, int y) const {
    const std::size_t at = static_cast<std::size_t>(y) * static_cast<std::size_t>(width) + static_cast<std::size_t>(x);
    Vec4 value = image[at];
    const float weight = base != nullptr ? base[at].weight() : value.weight();
    if (weight == 0) return;
    if (next.from != nullptr) value = value - next(x, y);
    Vec4& target = to[static_cast<std::size_t>(y) * static_cast<std::size_t>(tile_width) + static_cast<std::size_t>(x)];
    target = target + weight * value.with_weight(1);
  }
};

/// Adds the smaller bands to a band of the tile.
struct Collapse {
  Vec4* band;
  int width;
  Doubler next;
  bool divides;  // by the sum of the weights

  /// Completes one pixel of the band.
  /// @param x Column of the band.
  /// @param y Row of the band.
  AUTOPANOSTITCH_PIXEL void operator()(int x, int y) const {
    Vec4& target = band[static_cast<std::size_t>(y) * static_cast<std::size_t>(width) + static_cast<std::size_t>(x)];
    const float weight = target.weight();
    if (divides) target = weight > 0 ? (1 / weight) * target : Vec4::zero();
    if (next.from != nullptr) target = target + next(x, y);
  }
};

/// Colors as bytes, and the rows and columns with image pixels.
struct Finish {
  const Vec4* from;    // first pixel that is written
  const float* total;  // covered where it is not 0; null: use the weights of `from`
  int tile_width;
  int width;
  bool divides;
  std::uint8_t background;
  std::uint8_t* to;
  std::uint8_t* rows;
  std::uint8_t* columns;

  /// Writes one pixel.
  /// @param x Column of the written part.
  /// @param y Row of the written part.
  AUTOPANOSTITCH_PIXEL void operator()(int x, int y) const {
    const std::size_t at =
        static_cast<std::size_t>(y) * static_cast<std::size_t>(tile_width) + static_cast<std::size_t>(x);
    std::uint8_t* out =
        to + 3 * (static_cast<std::size_t>(y) * static_cast<std::size_t>(width) + static_cast<std::size_t>(x));
    const Vec4 value = from[at];
    const float weight = total != nullptr ? total[at] : value.weight();
    if (weight <= 0) {
      out[0] = out[1] = out[2] = background;
      return;
    }
    const Color color = divides ? ((1 / weight) * value).color() : value.color();
    out[0] = to_byte(color.r);
    out[1] = to_byte(color.g);
    out[2] = to_byte(color.b);
    set_flag(rows + y);
    set_flag(columns + x);
  }

  /// Rounds a value of 0 ... 1 to 0 ... 255.
  /// @param value Red, green or blue; limited to 0 ... 1.
  /// @return The rounded byte.
  static AUTOPANOSTITCH_PIXEL std::uint8_t to_byte(float value) {
    return static_cast<std::uint8_t>(PixelFunctions::clamp(255 * value, 0.0F, 255.0F) + 0.5F);
  }
};

}  // namespace
}  // namespace autopanostitch

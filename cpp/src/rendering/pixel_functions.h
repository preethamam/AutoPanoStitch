#pragma once

// Calculations for single pixels. The CPU and the GPU use the same functions, so the
// formulas exist only once. This header must not include any library.

#include <cmath>
#include <cstddef>
#include <cstdint>

#ifdef __CUDACC__
#define AUTOPANOSTITCH_PIXEL __host__ __device__ __forceinline__
#elif defined(_MSC_VER)
#define AUTOPANOSTITCH_PIXEL __forceinline
#else
#define AUTOPANOSTITCH_PIXEL inline __attribute__((always_inline))
#endif

namespace autopanostitch {

/// Rays of the canvas in the form [sx * cy, sy, cx * cy + cz]: sx and cx belong to one
/// coordinate of the surface, cy, sy and cz to the other one. Round projections have an own
/// depth cz and a mask for every pixel.
struct RayView {
  const float* sx = nullptr;
  const float* cx = nullptr;
  const float* cy = nullptr;
  const float* sy = nullptr;
  const float* cz = nullptr;
  const float* depth = nullptr;  // instead of cz, if not null
  const std::uint8_t* visible = nullptr;
  int width = 0;  // of depth and visible
  bool is_transposed = false;
};

/// Mapping from rays to the pixels of an image, and the weight of these pixels.
struct ImageFrame {
  float m[9] = {};  // row by row
  float height = 0;
  float width = 0;
  bool weighs_angle = false;
  bool feathers = true;  // the weight falls to the borders of the image
};

/// Pixels of an image, the channels next to each other.
template <typename T>
struct PixelView {
  const T* data = nullptr;
  int height = 0;
  int width = 0;
  float to_unit = 1;  // factor that brings the values to 0 ... 1
};

/// Position in an image, and the weight of the image there.
struct ProjectedPixel {
  float u;
  float v;
  float weight;  // 0 outside of the image
};

/// Red, green and blue, 0 ... 1.
struct Color {
  float r = 0;
  float g = 0;
  float b = 0;
};

/// Functions without a state that the CPU and the GPU can call.
class PixelFunctions {
 public:
  /// The smaller one of two values.
  /// @param a First value.
  /// @param b Second value.
  /// @return a or b.
  template <typename T>
  static AUTOPANOSTITCH_PIXEL T smaller(T a, T b) {
    return a < b ? a : b;
  }
  /// The larger one of two values.
  /// @param a First value.
  /// @param b Second value.
  /// @return a or b.
  template <typename T>
  static AUTOPANOSTITCH_PIXEL T larger(T a, T b) {
    return a > b ? a : b;
  }
  /// The value, or the limit that it exceeds.
  /// @param value Value to limit.
  /// @param low Lower limit.
  /// @param high Upper limit.
  /// @return The limited value.
  template <typename T>
  static AUTOPANOSTITCH_PIXEL T clamp(T value, T low, T high) {
    return smaller(larger(value, low), high);
  }

  /// Product that is rounded before it is added to something. GPUs would skip this rounding and
  /// then decide differently from the CPU whether a pixel at the border is inside of an image.
  /// @param a First value.
  /// @param b Second value.
  /// @return The rounded product.
  static AUTOPANOSTITCH_PIXEL float product(float a, float b) {
#ifdef __CUDA_ARCH__
    return __fmul_rn(a, b);
#else
    return a * b;
#endif
  }

  /// Position of the canvas pixel (x, y) in an image, and its weight. The CPU and the GPU agree on
  /// the pixels inside of the image.
  /// @param rays Rays of the canvas.
  /// @param frame Mapping from the rays to the image.
  /// @param x Column in the table of the rays.
  /// @param y Row in the table of the rays.
  /// @return Position in pixels; the weight is 0 outside of the image.
  static AUTOPANOSTITCH_PIXEL ProjectedPixel project(const RayView& rays, const ImageFrame& frame, int x, int y) {
    constexpr float min_depth = 1e-6F;
    constexpr float min_weight = 1e-4F;
    const int a = rays.is_transposed ? y : x;
    const int b = rays.is_transposed ? x : y;
    const std::size_t at =
        static_cast<std::size_t>(y) * static_cast<std::size_t>(rays.width) + static_cast<std::size_t>(x);
    const float ray_x = product(rays.sx[a], rays.cy[b]);
    const float ray_y = rays.sy[b];
    const float ray_z = product(rays.cx[a], rays.cy[b]) + (rays.depth != nullptr ? rays.depth[at] : rays.cz[b]);
    const auto along = [&](int row) {
      return product(frame.m[row], ray_x) + product(frame.m[row + 1], ray_y) + product(frame.m[row + 2], ray_z);
    };
    float depth = along(6);
    bool is_inside = depth > min_depth && (rays.visible == nullptr || rays.visible[at] != 0);
    depth = larger(depth, min_depth);
    ProjectedPixel result;
    result.u = along(0) / depth;
    result.v = along(3) / depth;
    is_inside =
        is_inside && result.u >= 0 && result.u <= frame.width - 1 && result.v >= 0 && result.v <= frame.height - 1;
    result.weight = 0;
    if (!is_inside) return result;
    float weight = 1;
    if (frame.weighs_angle) weight = depth * depth / (ray_x * ray_x + ray_y * ray_y + ray_z * ray_z);
    if (frame.feathers) {
      const float half_width = larger(frame.width - 1, 1.0F) / 2;
      const float half_height = larger(frame.height - 1, 1.0F) / 2;
      weight *=
          (1 - std::fabs(result.u - half_width) / half_width) * (1 - std::fabs(result.v - half_height) / half_height);
    }
    result.weight = larger(weight, min_weight);
    return result;
  }

  /// Bilinear color at a position of the image `frame`; the image in memory can be smaller.
  /// @param image Pixels in memory.
  /// @param frame Size of the image that u and v refer to.
  /// @param u Column in the image.
  /// @param v Row in the image.
  /// @return The color, 0 ... 1; outside of the image that of its border.
  template <typename T>
  static AUTOPANOSTITCH_PIXEL Color sample(const PixelView<T>& image, const ImageFrame& frame, float u, float v) {
    const auto last_x = static_cast<float>(image.width - 1);
    const auto last_y = static_cast<float>(image.height - 1);
    u = clamp((u + 0.5F) * (static_cast<float>(image.width) / frame.width) - 0.5F, 0.0F, last_x);
    v = clamp((v + 0.5F) * (static_cast<float>(image.height) / frame.height) - 0.5F, 0.0F, last_y);
    const int x = larger(smaller(static_cast<int>(u), image.width - 2), 0);
    const int y = larger(smaller(static_cast<int>(v), image.height - 2), 0);
    u -= static_cast<float>(x);
    v -= static_cast<float>(y);
    const std::size_t row = static_cast<std::size_t>(image.width) * 3;
    const T* p = image.data + static_cast<std::size_t>(y) * row + static_cast<std::size_t>(x) * 3;
    const T* q = image.height > 1 ? p + row : p;
    const int right = image.width > 1 ? 3 : 0;
    const float w00 = (1 - u) * (1 - v) * image.to_unit;
    const float w01 = u * (1 - v) * image.to_unit;
    const float w10 = (1 - u) * v * image.to_unit;
    const float w11 = u * v * image.to_unit;
    const auto mix = [&](int c) {
      return w00 * static_cast<float>(p[c]) + w01 * static_cast<float>(p[right + c]) + w10 * static_cast<float>(q[c]) +
             w11 * static_cast<float>(q[right + c]);
    };
    return {mix(0), mix(1), mix(2)};
  }
};

/// Values on a coarse grid that covers the canvas.
struct GridMap {
  int height = 0;
  int width = 0;
  float step_x = 1;  // canvas pixels per value
  float step_y = 1;

  /// Four values around a canvas pixel and their weights.
  struct Corners {
    int x, y, right, down;
    float fx, fy;
  };
  /// The values around the canvas pixel (x, y); outside of the grid the last ones continue.
  /// @param x Column of the canvas.
  /// @param y Row of the canvas.
  /// @return First value, steps to the others and the weights.
  [[nodiscard]] AUTOPANOSTITCH_PIXEL Corners corners(int x, int y) const {
    float u = (static_cast<float>(x) + 0.5F) / step_x - 0.5F;
    float v = (static_cast<float>(y) + 0.5F) / step_y - 0.5F;
    u = PixelFunctions::clamp(u, 0.0F, static_cast<float>(width - 1));
    v = PixelFunctions::clamp(v, 0.0F, static_cast<float>(height - 1));
    Corners result{};
    result.x = static_cast<int>(u);
    result.y = static_cast<int>(v);
    result.right = result.x + 1 < width ? 1 : 0;
    result.down = result.y + 1 < height ? width : 0;
    result.fx = u - static_cast<float>(result.x);
    result.fy = v - static_cast<float>(result.y);
    return result;
  }

  /// Bilinear value at the canvas pixel (x, y).
  /// @param values Values of the grid, row by row.
  /// @param x Column of the canvas.
  /// @param y Row of the canvas.
  /// @return The interpolated value.
  [[nodiscard]] AUTOPANOSTITCH_PIXEL float sample(const float* values, int x, int y) const {
    const Corners c = corners(x, y);
    const float* p = values + static_cast<std::size_t>(c.y) * static_cast<std::size_t>(width) + c.x;
    return (1 - c.fy) * ((1 - c.fx) * p[0] + c.fx * p[c.right]) +
           c.fy * ((1 - c.fx) * p[c.down] + c.fx * p[c.down + c.right]);
  }

  /// Share of a label around a canvas pixel.
  /// @param labels Labels of the grid, row by row.
  /// @param label The label to look for.
  /// @param x Column of the canvas.
  /// @param y Row of the canvas.
  /// @return 0 ... 1.
  [[nodiscard]] AUTOPANOSTITCH_PIXEL float share(const std::uint16_t* labels, int label, int x, int y) const {
    const Corners c = corners(x, y);
    const std::uint16_t* p = labels + static_cast<std::size_t>(c.y) * static_cast<std::size_t>(width) + c.x;
    const auto is = [label](std::uint16_t value) { return value == label ? 1.0F : 0.0F; };
    return (1 - c.fy) * ((1 - c.fx) * is(p[0]) + c.fx * is(p[c.right])) +
           c.fy * ((1 - c.fx) * is(p[c.down]) + c.fx * is(p[c.down + c.right]));
  }
};

}  // namespace autopanostitch

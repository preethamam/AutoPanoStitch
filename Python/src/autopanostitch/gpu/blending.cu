// Blending on the GPU. The formulas are those of pixel_kernels.py and cpu_backend.py; change
// them together. The program is compiled without contraction, so that both round in the same way.

using uint8_t = unsigned char;
using uint16_t = unsigned short;
using int64_t = long long;

namespace {

constexpr int block_width = 32;
constexpr int block_height = 8;

// Color and weight
struct Color {
  float r, g, b, w;
};

__device__ __forceinline__ Color operator+(Color a, Color b) {
  return {a.r + b.r, a.g + b.g, a.b + b.b, a.w + b.w};
}
__device__ __forceinline__ Color operator*(float a, Color b) {
  return {a * b.r, a * b.g, a * b.b, a * b.w};
}

template <typename T>
__device__ __forceinline__ T smaller(T a, T b) {
  return a < b ? a : b;
}
template <typename T>
__device__ __forceinline__ T larger(T a, T b) {
  return a > b ? a : b;
}
template <typename T>
__device__ __forceinline__ T clamp(T value, T low, T high) {
  return smaller(larger(value, low), high);
}

struct Projected {
  float u, v;
  float weight;  // 0 outside of the image
};

// Values on a coarse grid that covers the canvas
template <typename T>
struct Grid {
  const T* values;
  int height, width;
  float step_x, step_y;  // canvas pixels per value

  template <typename Function>
  __device__ __forceinline__ float mix(int x, int y, Function value) const {
    const float u = clamp((static_cast<float>(x) + 0.5F) / step_x - 0.5F, 0.0F, static_cast<float>(width - 1));
    const float v = clamp((static_cast<float>(y) + 0.5F) / step_y - 0.5F, 0.0F, static_cast<float>(height - 1));
    const int j = static_cast<int>(u);
    const int i = static_cast<int>(v);
    const int right = smaller(j + 1, width - 1);
    const T* a = values + static_cast<int64_t>(i) * width;
    const T* b = values + static_cast<int64_t>(smaller(i + 1, height - 1)) * width;
    const float fx = u - static_cast<float>(j);
    const float fy = v - static_cast<float>(i);
    return (1 - fy) * ((1 - fx) * value(a[j]) + fx * value(a[right])) +
           fy * ((1 - fx) * value(b[j]) + fx * value(b[right]));
  }
};

}  // namespace

// Image of a tile. GpuBackend.IMAGE describes the same structure.
struct Image {
  const float *sx, *cx, *cy, *sy, *cz;
  const float* depth;      // instead of cz, if not null
  const uint8_t* visible;  // may be null
  const uint8_t* pixels;
  Grid<float> block_gains;  // may have no values
  float m[9];
  float frame_height, frame_width;
  float gains[3];
  int ray_width;  // of depth and visible
  int is_transposed, weighs_angle, feathers;
  int height, width;            // of pixels
  int canvas_top, canvas_left;  // of the tile

  __device__ __forceinline__ Projected project(int x, int y) const {
    constexpr float min_depth = 1e-6F;
    constexpr float min_weight = 1e-4F;
    const int a = is_transposed ? y : x;
    const int b = is_transposed ? x : y;
    const int64_t at = static_cast<int64_t>(y) * ray_width + x;
    const float ray_x = sx[a] * cy[b];
    const float ray_y = sy[b];
    const float ray_z = cx[a] * cy[b] + (depth != nullptr ? depth[at] : cz[b]);
    float z = m[6] * ray_x + m[7] * ray_y + m[8] * ray_z;
    bool is_inside = z > min_depth && (visible == nullptr || visible[at] != 0);
    z = larger(z, min_depth);
    Projected result;
    result.u = (m[0] * ray_x + m[1] * ray_y + m[2] * ray_z) / z;
    result.v = (m[3] * ray_x + m[4] * ray_y + m[5] * ray_z) / z;
    const float right = frame_width - 1;
    const float bottom = frame_height - 1;
    is_inside = is_inside && result.u >= 0 && result.u <= right && result.v >= 0 && result.v <= bottom;
    result.weight = 0;
    if (!is_inside) return result;
    float weight = 1;
    if (weighs_angle) weight = z * z / (ray_x * ray_x + ray_y * ray_y + ray_z * ray_z);
    if (feathers) {
      const float half_width = larger(right, 1.0F) / 2;
      const float half_height = larger(bottom, 1.0F) / 2;
      weight *= (1 - fabsf(result.u - half_width) / half_width) * (1 - fabsf(result.v - half_height) / half_height);
    }
    result.weight = larger(weight, min_weight);
    return result;
  }

  __device__ __forceinline__ Color color(const Projected& at, int x, int y, float weight) const {
    constexpr float to_unit = 1.0F / 255;
    float u = (at.u + 0.5F) * (static_cast<float>(width) / frame_width) - 0.5F;
    float v = (at.v + 0.5F) * (static_cast<float>(height) / frame_height) - 0.5F;
    u = clamp(u, 0.0F, static_cast<float>(width - 1));
    v = clamp(v, 0.0F, static_cast<float>(height - 1));
    const int column = larger(smaller(static_cast<int>(u), width - 2), 0);
    const int row = larger(smaller(static_cast<int>(v), height - 2), 0);
    u -= static_cast<float>(column);
    v -= static_cast<float>(row);
    const uint8_t* p = pixels + 3 * (static_cast<int64_t>(row) * width + column);
    const uint8_t* q = height > 1 ? p + 3 * static_cast<int64_t>(width) : p;
    const int right = width > 1 ? 3 : 0;
    const float w00 = (1 - u) * (1 - v) * to_unit;
    const float w01 = u * (1 - v) * to_unit;
    const float w10 = (1 - u) * v * to_unit;
    const float w11 = u * v * to_unit;
    float gain = 1;
    if (block_gains.values != nullptr)
      gain = block_gains.mix(canvas_left + x, canvas_top + y, [](float value) { return value; });
    float c[3];
    for (int k = 0; k < 3; ++k) {
      c[k] = w00 * static_cast<float>(p[k]) + w01 * static_cast<float>(p[right + k]) +
             w10 * static_cast<float>(q[k]) + w11 * static_cast<float>(q[right + k]);
      c[k] = c[k] * gains[k] * gain;
    }
    return {c[0], c[1], c[2], weight};
  }
};

// Weights of the samples before, at and after a position when an image is enlarged by 2
struct Doubler {
  const Color* from;  // may be null
  int height, width;
  float even[3], odd[3];

  __device__ __forceinline__ Color operator()(int x, int y) const {
    const int j = x / 2;
    const int i = y / 2;
    const float* a = x % 2 == 0 ? even : odd;
    const float* b = y % 2 == 0 ? even : odd;
    const Color* row[3] = {from + static_cast<int64_t>(larger(i - 1, 0)) * width,
                           from + static_cast<int64_t>(i) * width,
                           from + static_cast<int64_t>(smaller(i + 1, height - 1)) * width};
    const auto column = [&](int at) {
      Color sum{0, 0, 0, 0};
      for (int k = 0; k < 3; ++k)
        if (b[k] != 0) sum = sum + b[k] * row[k][at];
      return sum;
    };
    return a[0] * column(larger(j - 1, 0)) + a[1] * column(j) + a[2] * column(smaller(j + 1, width - 1));
  }
};

namespace {

__device__ __forceinline__ uint8_t to_byte(float value) {
  return static_cast<uint8_t>(clamp(255 * value, 0.0F, 255.0F) + 0.5F);
}

}  // namespace

// Position of the thread, inside of an area
#define PIXEL(height, width)                                         \
  const int x = blockIdx.x * block_width + threadIdx.x;              \
  const int y = blockIdx.y * block_height + threadIdx.y;             \
  if (x >= (width) || y >= (height)) return

extern "C" {

// In the kernels, (top, left) is the first pixel of an area with `rows` x `columns` pixels

__global__ void add_weight(Image image, int top, int left, int rows, int columns, float* total, int64_t pitch) {
  PIXEL(rows, columns);
  total[(top + y) * pitch + left + x] += image.project(left + x, top + y).weight;
}

__global__ void choose_label(Image image, int top, int left, int rows, int columns, const uint16_t* wanted,
                             int grid_height, int grid_width, float step_x, float step_y, int number, int label,
                             float* best, uint16_t* labels, int64_t pitch) {
  PIXEL(rows, columns);
  const float weight = image.project(left + x, top + y).weight;
  if (weight <= 0) return;
  const Grid<uint16_t> grid{wanted, grid_height, grid_width, step_x, step_y};
  const float share = grid.mix(image.canvas_left + left + x, image.canvas_top + top + y,
                               [&](uint16_t value) { return value == number ? 1.0F : 0.0F; });
  const float score = share + 1e-3F * weight;
  const int64_t at = (top + y) * pitch + left + x;
  if (score <= best[at]) return;
  best[at] = score;
  labels[at] = static_cast<uint16_t>(label);
}

__global__ void mark_labels(const uint16_t* labels, int rows, int columns, uint8_t* in_row, uint8_t* in_column) {
  PIXEL(rows, columns);
  const int label = labels[static_cast<int64_t>(y) * columns + x];
  if (label == 0) return;
  in_row[static_cast<int64_t>(label - 1) * rows + y] = 1;
  in_column[static_cast<int64_t>(label - 1) * columns + x] = 1;
}

__global__ void warp(Image image, int top, int left, int rows, int columns, const uint16_t* labels, int label,
                     const float* total, int64_t pitch, Color* target) {
  PIXEL(rows, columns);
  const Projected at = image.project(left + x, top + y);
  const int64_t tile = (top + y) * pitch + left + x;
  Color result{0, 0, 0, 0};
  if (labels != nullptr) {
    result = image.color(at, left + x, top + y, labels[tile] == label ? 1.0F : 0.0F);
  } else if (at.weight > 0) {
    result = image.color(at, left + x, top + y, at.weight / larger(total[tile], 1e-8F));
  }
  target[static_cast<int64_t>(y) * columns + x] = result;
}

__global__ void warp_weight(Image image, int top, int left, int rows, int columns, Color* target) {
  PIXEL(rows, columns);
  target[static_cast<int64_t>(y) * columns + x] = {0, 0, 0, image.project(left + x, top + y).weight};
}

__global__ void overlay(Image image, int top, int left, int rows, int columns, int is_sum, int is_heaviest,
                        Color* target, int64_t pitch) {
  PIXEL(rows, columns);
  const Projected at = image.project(left + x, top + y);
  Color& to = target[(top + y) * pitch + left + x];
  if (at.weight <= 0 || (is_heaviest && at.weight <= to.w)) return;
  Color color = image.color(at, left + x, top + y, 1);
  if (is_sum) {
    to = to + at.weight * color;
  } else {
    color.w = at.weight;
    to = color;
  }
}

// Every second row (or column) of a smooth image with `height` x `width` pixels
__global__ void halve_rows(const Color* from, int height, int width, const float* taps, int count, int first,
                           int extends_weight, Color* target) {
  PIXEL(height / 2, width);
  Color sum{0, 0, 0, 0};
  for (int t = 0; t < count; ++t) {
    const int at = 2 * y + first + t;
    const int inside = clamp(at, 0, height - 1);
    Color value = from[static_cast<int64_t>(inside) * width + x];
    if (at != inside && !extends_weight) value.w = 0;
    sum = sum + taps[t] * value;
  }
  target[static_cast<int64_t>(y) * width + x] = sum;
}

__global__ void halve_columns(const Color* from, int height, int width, const float* taps, int count, int first,
                              int extends_weight, Color* target) {
  PIXEL(height, width / 2);
  Color sum{0, 0, 0, 0};
  for (int t = 0; t < count; ++t) {
    const int at = 2 * x + first + t;
    const int inside = clamp(at, 0, width - 1);
    Color value = from[static_cast<int64_t>(y) * width + inside];
    if (at != inside && !extends_weight) value.w = 0;
    sum = sum + taps[t] * value;
  }
  target[static_cast<int64_t>(y) * (width / 2) + x] = sum;
}

__global__ void add_band(const Color* image, int rows, int columns, Doubler next, const Color* base, Color* target,
                         int64_t pitch) {
  PIXEL(rows, columns);
  const int64_t at = static_cast<int64_t>(y) * columns + x;
  Color value = image[at];
  const float weight = base != nullptr ? base[at].w : value.w;
  if (weight == 0) return;
  if (next.from != nullptr) value = value + -1.0F * next(x, y);
  value.w = 1;
  Color& to = target[y * pitch + x];
  to = to + weight * value;
}

__global__ void collapse(Color* band, int rows, int columns, Doubler next, int divides) {
  PIXEL(rows, columns);
  Color& to = band[static_cast<int64_t>(y) * columns + x];
  if (divides) to = to.w > 0 ? (1 / to.w) * to : Color{0, 0, 0, 0};
  if (next.from != nullptr) to = to + next(x, y);
}

__global__ void finish(const Color* image, const float* total, int64_t pitch, int rows, int columns, int divides,
                       int background, uint8_t* target, uint8_t* in_row, uint8_t* in_column) {
  PIXEL(rows, columns);
  Color value = image[y * pitch + x];
  const float weight = total != nullptr ? total[y * pitch + x] : value.w;
  uint8_t* to = target + 3 * (static_cast<int64_t>(y) * columns + x);
  if (weight <= 0) {
    to[0] = to[1] = to[2] = static_cast<uint8_t>(background);
    return;
  }
  if (divides) value = (1 / weight) * value;
  to[0] = to_byte(value.r);
  to[1] = to_byte(value.g);
  to[2] = to_byte(value.b);
  in_row[y] = 1;
  in_column[x] = 1;
}

}  // extern "C"

#include "images/image_resizer.h"

#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace autopanostitch {

Raster ImageResizer::reduce_to_limits(Raster image, double max_height, double max_width) {
  const double scale = std::min(max_height / image.height(), max_width / image.width());
  return scale < 1 ? resize(image, scale) : image;
}

ImageResizer::Weights ImageResizer::weights(Kernel kernel, int input, int output, double scale) {
  const auto value = [kernel](double x) {
    x = std::abs(x);
    if (kernel == Kernel::linear) return std::max(1 - x, 0.0);
    if (x <= 1) return (1.5 * x - 2.5) * x * x + 1;
    if (x <= 2) return ((-0.5 * x + 2.5) * x - 4) * x + 2;
    return 0.0;
  };
  const double shrink = std::min(scale, 1.0);  // a wider kernel avoids aliasing
  const double width = (kernel == Kernel::linear ? 2 : 4) / shrink;
  Weights result;
  result.taps = static_cast<int>(std::ceil(width)) + 2;
  const auto taps = static_cast<std::size_t>(result.taps);
  result.index.resize(static_cast<std::size_t>(output) * taps);
  result.weight.resize(result.index.size());
  std::vector<double> row(taps);

  for (int i = 0; i < output; ++i) {
    // Position in the input; the formula counts from 1, as MATLAB does
    const double center = (i + 1) / scale + 0.5 * (1 - 1 / scale);
    const int left = static_cast<int>(std::floor(center - width / 2));
    double sum = 0;
    for (std::size_t t = 0; t < taps; ++t) {
      row[t] = shrink * value(shrink * (center - (left + static_cast<int>(t))));
      sum += row[t];
    }
    for (std::size_t t = 0; t < taps; ++t) {
      int at = (left + static_cast<int>(t) - 1) % (2 * input);  // mirrored at the borders
      if (at < 0) at += 2 * input;
      if (at >= input) at = 2 * input - 1 - at;
      result.index[static_cast<std::size_t>(i) * taps + t] = at;
      result.weight[static_cast<std::size_t>(i) * taps + t] = static_cast<float>(row[t] / sum);
    }
  }
  return result;
}

Raster ImageResizer::resize(const Raster& image, double scale) {
  const int height = std::max(1, static_cast<int>(std::ceil(scale * image.height())));
  const int width = std::max(1, static_cast<int>(std::ceil(scale * image.width())));
  return resize(image, weights(Kernel::cubic, image.height(), height, scale),
                weights(Kernel::cubic, image.width(), width, scale));
}

Raster ImageResizer::resize_to(const Raster& image, int height, int width) {
  return resize(image, weights(Kernel::cubic, image.height(), height, static_cast<double>(height) / image.height()),
                weights(Kernel::cubic, image.width(), width, static_cast<double>(width) / image.width()));
}

Raster ImageResizer::resize(const Raster& image, const Weights& vertical, const Weights& horizontal) {
  const int height = static_cast<int>(vertical.index.size()) / vertical.taps;
  const int width = static_cast<int>(horizontal.index.size()) / horizontal.taps;
  const int channels = image.channels();
  const std::size_t stride = image.stride();
  Raster result{height, width, channels};
  const auto to_byte = [](float value) { return static_cast<std::uint8_t>(std::clamp(value, 0.0F, 255.0F) + 0.5F); };

  tbb::parallel_for(tbb::blocked_range<int>(0, height, 32), [&](const tbb::blocked_range<int>& rows) {
    std::vector<float> line(stride);
    for (int y = rows.begin(); y < rows.end(); ++y) {
      std::ranges::fill(line, 0.0F);
      for (int t = 0; t < vertical.taps; ++t) {
        const std::size_t k =
            static_cast<std::size_t>(y) * static_cast<std::size_t>(vertical.taps) + static_cast<std::size_t>(t);
        const float weight = vertical.weight[k];
        if (weight == 0) continue;
        const std::uint8_t* from = image.row(vertical.index[k]);
        for (std::size_t x = 0; x < stride; ++x) line[x] += weight * static_cast<float>(from[x]);
      }
      // MATLAB stores the first pass as uint8, too
      for (float& value : line) value = static_cast<float>(to_byte(value));

      std::uint8_t* to = result.row(y);
      for (int x = 0; x < width; ++x) {
        const std::size_t first = static_cast<std::size_t>(x) * static_cast<std::size_t>(horizontal.taps);
        for (int c = 0; c < channels; ++c) {
          float sum = 0;
          for (std::size_t t = 0; t < static_cast<std::size_t>(horizontal.taps); ++t)
            sum += horizontal.weight[first + t] *
                   line[static_cast<std::size_t>(horizontal.index[first + t] * channels + c)];
          *to++ = to_byte(sum);
        }
      }
    }
  });
  return result;
}

std::vector<float> ImageResizer::reduce_smoothly(const Raster& image, int height, int width) {
  const Weights vertical =
      weights(Kernel::linear, image.height(), height, static_cast<double>(height) / image.height());
  const Weights horizontal = weights(Kernel::linear, image.width(), width, static_cast<double>(width) / image.width());
  const std::size_t stride = image.stride();
  const auto channels = static_cast<std::size_t>(image.channels());
  const auto taps = static_cast<std::size_t>(horizontal.taps);
  const std::size_t result_stride = static_cast<std::size_t>(width) * channels;
  std::vector<float> result(static_cast<std::size_t>(height) * result_stride);
  tbb::parallel_for(tbb::blocked_range<int>(0, height, 8), [&](const tbb::blocked_range<int>& rows) {
    std::vector<float> line(stride);
    for (int y = rows.begin(); y < rows.end(); ++y) {
      std::ranges::fill(line, 0.0F);
      for (int t = 0; t < vertical.taps; ++t) {
        const std::size_t k =
            static_cast<std::size_t>(y) * static_cast<std::size_t>(vertical.taps) + static_cast<std::size_t>(t);
        const float weight = vertical.weight[k] / 255;
        if (weight == 0) continue;
        const std::uint8_t* from = image.row(vertical.index[k]);
        for (std::size_t x = 0; x < stride; ++x) line[x] += weight * static_cast<float>(from[x]);
      }
      float* to = result.data() + static_cast<std::size_t>(y) * result_stride;
      for (std::size_t x = 0; x < static_cast<std::size_t>(width); ++x)
        for (std::size_t c = 0; c < channels; ++c) {
          float sum = 0;
          for (std::size_t t = x * taps; t < (x + 1) * taps; ++t)
            sum += horizontal.weight[t] * line[static_cast<std::size_t>(horizontal.index[t]) * channels + c];
          *to++ = sum;
        }
    }
  });
  return result;
}

}  // namespace autopanostitch

#include "images/tone_range.h"

#include <tbb/enumerable_thread_specific.h>
#include <tbb/parallel_for.h>

#include <algorithm>
#include <cstddef>
#include <numeric>

#include "images/image_source.h"

namespace autopanostitch {

ToneRange::ToneRange(int low, int high) : low_{low}, high_{high}, table_(levels) {
  const std::int64_t span = high - low;
  // Rounded with whole numbers, so that all versions of the program give the same
  for (int value = 0; value < levels; ++value) {
    const std::int64_t above = std::clamp<std::int64_t>(value - low, 0, span);
    table_[static_cast<std::size_t>(value)] = static_cast<std::uint8_t>((510 * above + span) / (2 * span));
  }
}

ToneRange ToneRange::of_counts(std::span<const std::uint64_t> counts) {
  const std::uint64_t total = std::accumulate(counts.begin(), counts.end(), std::uint64_t{0});
  int low = -1;
  int high = -1;
  std::uint64_t below = 0;
  for (std::size_t value = 0; value < counts.size() && high < 0; ++value) {
    below += counts[value];
    if (low < 0 && 1000 * below > total) low = static_cast<int>(value);
    if (1000 * below >= 999 * total) high = static_cast<int>(value);
  }
  low = std::max(low, 0);
  if (high <= low) {  // a single value
    low = std::min(low, levels - 2);
    high = low + 1;
  }
  return {low, high};
}

std::optional<ToneRange> ToneRange::of(const ImageSource& source) {
  using Counts = std::vector<std::uint64_t>;
  tbb::enumerable_thread_specific<Counts> parts;
  tbb::parallel_for(std::size_t{0}, source.size(), [&](std::size_t i) {
    // The first bytes tell the format; only TIFF files have to be read completely to know the number of bits
    if (!source.image(i, ImageFile::head_size).can_be_deep()) return;
    const DeepRaster image = source.image(i).read_deep();
    if (image.values.empty()) return;
    Counts& counts = parts.local();
    counts.resize(levels);
    for (const std::uint16_t value : image.values) ++counts[value];
  });
  Counts total;
  for (const Counts& part : parts) {
    if (part.empty()) continue;
    total.resize(levels);
    std::ranges::transform(total, part, total.begin(), std::plus{});
  }
  if (total.empty()) return std::nullopt;
  return of_counts(total);
}

Raster ToneRange::reduce(const DeepRaster& image) const {
  Raster reduced{image.height, image.width, 3};
  std::ranges::transform(image.values, reduced.row(0), [this](std::uint16_t value) { return table_[value]; });
  return reduced;
}

}  // namespace autopanostitch

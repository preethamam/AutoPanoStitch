#include "autopanostitch/raster.h"

#include <stdexcept>

namespace autopanostitch {

Raster::Raster(int height, int width, int channels) : height_{height}, width_{width}, channels_{channels} {
  if (height < 1 || width < 1 || channels < 1) throw std::invalid_argument("An image needs at least one pixel.");
  values_.resize(static_cast<std::size_t>(height) * stride());
}

Raster Raster::gray() const {
  if (channels_ != 3) return *this;
  Raster result{height_, width_, 1};
  for (int y = 0; y < height_; ++y) {
    const std::uint8_t* from = row(y);
    std::uint8_t* to = result.row(y);
    for (int x = 0; x < width_; ++x, from += 3) {
      const double value = 0.298936021293775 * from[0] + 0.587043074451121 * from[1] + 0.114020904255103 * from[2];
      to[x] = static_cast<std::uint8_t>(value + 0.5);
    }
  }
  return result;
}

}  // namespace autopanostitch

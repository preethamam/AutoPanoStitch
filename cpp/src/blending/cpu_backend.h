#pragma once

#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>
#include <tbb/task_arena.h>

#include <cstring>
#include <new>

#include "blending/arena.h"
#include "blending/tile_job.h"

namespace autopanostitch {

/// Blends tiles on the CPU; see TileBlender.
class CpuBackend {
 public:
  /// Call function(x, y) for every pixel of an area, several rows at the same time.
  /// @param height Rows of the area.
  /// @param width Columns of the area.
  /// @param function Calculation for the pixel (x, y).
  template <typename Function>
  void run(int height, int width, const Function& function) {
    // A thread that waits here must not start another tile, which needs its own memory
    const int grain = std::max(1, 65536 / std::max(width, 1));
    tbb::this_task_arena::isolate([&] {
      tbb::parallel_for(tbb::blocked_range<int>(0, height, grain), [&](const tbb::blocked_range<int>& rows) {
        for (int y = rows.begin(); y < rows.end(); ++y)
          for (int x = 0; x < width; ++x) function(x, y);
      });
    });
  }

  /// Memory that is not cleared.
  /// @param count Number of values.
  /// @return Address of the memory.
  template <typename T>
  T* take(std::size_t count) {
    return memory_.take<T>(count);
  }
  /// Memory filled with zeros.
  /// @param count Number of values.
  /// @return Address of the memory.
  template <typename T>
  T* zeros(std::size_t count) {
    T* result = memory_.take<T>(count);
    std::memset(static_cast<void*>(result), 0, count * sizeof(T));
    return result;
  }
  /// Values for the calculations; the CPU can use them where they are.
  /// @param values First value.
  /// @return The same address.
  template <typename T>
  const T* upload(const T* values, std::size_t /*count*/) {
    return values;
  }
  /// Pixels of an image, also without a copy.
  /// @param image Image in memory.
  /// @return Address of its first value.
  [[nodiscard]] const std::uint8_t* pixels(const PixelView<std::uint8_t>& image) const { return image.data; }
  /// Copy a result of `height` rows with `width` bytes each to rows that are `stride` bytes apart.
  /// @param from Result without gaps between the rows.
  /// @param width Bytes per row.
  /// @param height Number of rows.
  /// @param to Address of the first row to write.
  /// @param stride Bytes from one written row to the next.
  void download(const std::uint8_t* from, std::size_t width, int height, std::uint8_t* to, std::size_t stride) const {
    for (int y = 0; y < height; ++y)
      std::memcpy(to + static_cast<std::size_t>(y) * stride, from + static_cast<std::size_t>(y) * width, width);
  }

  /// @return The current place in the memory.
  [[nodiscard]] auto mark() const noexcept { return memory_.mark(); }
  /// Return the memory that was taken after a mark.
  /// @param mark Place from mark().
  template <typename Mark>
  void release(Mark mark) noexcept {
    memory_.release(mark);
  }

 private:
  /// Aligned memory of the system for the arena.
  struct Heap {
    /// Allocate a block.
    /// @param bytes Size of the block.
    /// @return Its address, a multiple of 256.
    static void* take(std::size_t bytes) { return ::operator new(bytes, std::align_val_t{256}); }
    /// Free a block.
    /// @param data Address from take().
    static void give_back(void* data) noexcept { ::operator delete(data, std::align_val_t{256}); }
  };

  Arena<Heap> memory_{std::size_t{64} << 20};
};

}  // namespace autopanostitch

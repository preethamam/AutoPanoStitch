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

  template <typename T>
  T* take(std::size_t count) {
    return memory_.take<T>(count);
  }
  template <typename T>
  T* zeros(std::size_t count) {
    T* result = memory_.take<T>(count);
    std::memset(static_cast<void*>(result), 0, count * sizeof(T));
    return result;
  }
  template <typename T>
  const T* upload(const T* values, std::size_t /*count*/) {
    return values;
  }
  [[nodiscard]] const std::uint8_t* pixels(const PixelView<std::uint8_t>& image) const { return image.data; }
  void download(const std::uint8_t* from, std::size_t width, int height, std::uint8_t* to, std::size_t stride) const {
    for (int y = 0; y < height; ++y)
      std::memcpy(to + static_cast<std::size_t>(y) * stride, from + static_cast<std::size_t>(y) * width, width);
  }

  [[nodiscard]] auto mark() const noexcept { return memory_.mark(); }
  template <typename Mark>
  void release(Mark mark) noexcept {
    memory_.release(mark);
  }

 private:
  struct Heap {
    static void* take(std::size_t bytes) { return ::operator new(bytes, std::align_val_t{256}); }
    static void give_back(void* data) noexcept { ::operator delete(data, std::align_val_t{256}); }
  };

  Arena<Heap> memory_{std::size_t{64} << 20};
};

}  // namespace autopanostitch

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>

#include "blending/tile_job.h"

namespace autopanostitch {

/// Blends tiles on one GPU. The images stay in its memory for the next tiles.
class CudaBlender {
 public:
  /// `device` is the number of the GPU for CUDA.
  /// @param device Number of the GPU.
  explicit CudaBlender(int device);
  ~CudaBlender();
  CudaBlender(const CudaBlender&) = delete;
  CudaBlender(CudaBlender&&) = delete;
  CudaBlender& operator=(const CudaBlender&) = delete;
  CudaBlender& operator=(CudaBlender&&) = delete;

  /// Use this GPU for another panorama: forget its images and measure the free memory.
  void start();
  /// Return the memory if it is too much to keep it.
  void finish() noexcept;

  /// @return Largest number of tile pixels that fit into the free memory.
  [[nodiscard]] double most_pixels() const;

  /// Blend a tile; nothing if the memory is too small.
  /// @param job The tile, its images and the settings.
  /// @param to First pixel of the written part, in main memory.
  /// @param stride Bytes from one row to the next.
  /// @return Rows and columns with image pixels.
  [[nodiscard]] std::optional<CoveredLines> blend(const TileJob& job, std::uint8_t* to, std::size_t stride);

 private:
  class Backend;
  std::unique_ptr<Backend> backend_;
  int device_ = 0;
};

}  // namespace autopanostitch

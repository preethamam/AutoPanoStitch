#include <cuda_runtime.h>

#include <unordered_map>

#include "blending/arena.h"
#include "blending/tile_blender.h"
#include "cuda/cuda_blender.h"
#include "cuda/cuda_support.h"

namespace autopanostitch {
namespace {

constexpr int block_width = 32;
constexpr int block_height = 8;
constexpr double bytes_per_pixel = 90;  // labels, bands and one image

/// Calls a function for every pixel of an area.
/// @param function Calculation for the pixel (x, y).
/// @param height Number of rows.
/// @param width Number of columns.
template <typename Function>
__global__ void run_pixels(Function function, int height, int width) {
  const int x = static_cast<int>(blockIdx.x * block_width + threadIdx.x);
  const int y = static_cast<int>(blockIdx.y * block_height + threadIdx.y);
  if (x < width && y < height) function(x, y);
}

/// Memory of the current GPU for the arenas.
struct CudaMemory {
  /// Allocate a block; throws a CudaError if there is no room.
  /// @param bytes Size of the block.
  /// @return Its address on the GPU.
  static void* take(std::size_t bytes) {
    void* data = nullptr;
    CudaError::check(cudaMalloc(&data, bytes));
    return data;
  }
  /// Free a block.
  /// @param data Address from take().
  static void give_back(void* data) noexcept { cudaFree(data); }
};

}  // namespace

/// Runs the calculations on the current GPU; see TileBlender.
class CudaBlender::Backend {
 public:
  /// Forget the images and measure the free memory; that of this object counts as free.
  void start() {
    std::size_t total = 0;
    CudaError::check(cudaMemGetInfo(&free_, &total));
    free_ += memory_.size() + image_memory_.size();
    image_budget_ = free_ / 5;
    kept_ = total / 4;
    memory_.release({});
    forget_images();
  }

  /// Return the memory if it is more than a quarter of that of the GPU.
  void finish() noexcept {
    if (memory_.size() + image_memory_.size() > kept_) clear();
  }

  /// The functions from here to release() are those of CpuBackend, for the GPU.
  /// @param height Number of rows.
  /// @param width Number of columns.
  /// @param function Calculation for the pixel (x, y).
  template <typename Function>
  void run(int height, int width, const Function& function) {
    if (height <= 0 || width <= 0) return;
    const dim3 grid((width + block_width - 1) / block_width, (height + block_height - 1) / block_height);
    run_pixels<<<grid, dim3(block_width, block_height)>>>(function, height, width);
    CudaError::check(cudaGetLastError());
  }

  /// Memory that is not cleared.
  /// @param count Number of values.
  /// @return Address on the GPU.
  template <typename T>
  T* take(std::size_t count) {
    return memory_.take<T>(count);
  }
  /// Memory filled with zeros.
  /// @param count Number of values.
  /// @return Address on the GPU.
  template <typename T>
  T* zeros(std::size_t count) {
    T* result = memory_.take<T>(count);
    CudaError::check(cudaMemset(result, 0, count * sizeof(T)));
    return result;
  }
  /// Copy values to the GPU.
  /// @param values First value in main memory.
  /// @param count Number of values.
  /// @return Address on the GPU.
  template <typename T>
  const T* upload(const T* values, std::size_t count) {
    T* result = memory_.take<T>(count);
    CudaError::check(cudaMemcpy(result, values, count * sizeof(T), cudaMemcpyHostToDevice));
    return result;
  }
  /// Copy a result to main memory.
  /// @param from Result without gaps between the rows.
  /// @param width Bytes per row.
  /// @param height Number of rows.
  /// @param to Address of the first row to write.
  /// @param stride Bytes from one written row to the next.
  void download(const std::uint8_t* from, std::size_t width, int height, std::uint8_t* to, std::size_t stride) {
    CudaError::check(
        cudaMemcpy2D(to, stride, from, width, width, static_cast<std::size_t>(height), cudaMemcpyDeviceToHost));
  }

  /// Image on the GPU.
  /// @param image Image in main memory; it is copied when it is used for the first time.
  /// @return Address on the GPU.
  const std::uint8_t* pixels(const PixelView<std::uint8_t>& image) {
    const auto [entry, is_new] = images_.try_emplace(image.data, nullptr);
    if (is_new) {
      const std::size_t bytes = static_cast<std::size_t>(image.height) * static_cast<std::size_t>(image.width) * 3;
      auto* target = image_memory_.take<std::uint8_t>(bytes);
      CudaError::check(cudaMemcpy(target, image.data, bytes, cudaMemcpyHostToDevice));
      entry->second = target;
      image_bytes_ += bytes;
    }
    return entry->second;
  }

  /// @return The current place in the memory.
  [[nodiscard]] auto mark() const noexcept { return memory_.mark(); }
  /// Return the memory that was taken after a mark.
  /// @param mark Place from mark().
  template <typename Mark>
  void release(Mark mark) noexcept {
    memory_.release(mark);
  }

  /// Neighboring tiles need the same images, so they stay as long as there is room.
  void start_tile() noexcept {
    if (image_bytes_ > image_budget_) forget_images();
  }
  /// Return all memory to the GPU.
  void clear() noexcept {
    cudaDeviceSynchronize();
    memory_.clear();
    image_memory_.clear();
    forget_images();
  }

  /// @return Bytes that were free at start().
  [[nodiscard]] std::size_t free_memory() const noexcept { return free_; }

 private:
  /// The next tiles upload their images again.
  void forget_images() noexcept {
    images_.clear();
    image_memory_.release({});
    image_bytes_ = 0;
  }

  std::size_t free_ = 0;
  std::size_t kept_ = 0;
  std::size_t image_budget_ = 0;
  std::size_t image_bytes_ = 0;
  std::unordered_map<const std::uint8_t*, const std::uint8_t*> images_;  // by their address on the host
  Arena<CudaMemory> memory_{std::size_t{64} << 20};
  Arena<CudaMemory> image_memory_{std::size_t{128} << 20};
};

CudaBlender::CudaBlender(int device) {
  CudaError::check(cudaSetDevice(device));
  backend_ = std::make_unique<Backend>();
  device_ = device;
}

CudaBlender::~CudaBlender() { cudaSetDevice(device_); }

void CudaBlender::start() {
  CudaError::check(cudaSetDevice(device_));  // for this thread
  backend_->start();
}

void CudaBlender::finish() noexcept { backend_->finish(); }

double CudaBlender::most_pixels() const { return 0.7 * static_cast<double>(backend_->free_memory()) / bytes_per_pixel; }

std::optional<CoveredLines> CudaBlender::blend(const TileJob& job, std::uint8_t* to, std::size_t stride) {
  try {
    backend_->start_tile();
    return TileBlender<Backend>{*backend_}.blend(job, to, stride);
  } catch (const CudaError& error) {
    backend_->clear();
    if (!error.is_out_of_memory()) throw;
    return std::nullopt;
  }
}

}  // namespace autopanostitch

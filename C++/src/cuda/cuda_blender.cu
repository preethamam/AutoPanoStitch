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

template <typename Function>
__global__ void run_pixels(Function function, int height, int width) {
  const int x = static_cast<int>(blockIdx.x * block_width + threadIdx.x);
  const int y = static_cast<int>(blockIdx.y * block_height + threadIdx.y);
  if (x < width && y < height) function(x, y);
}

struct CudaMemory {
  static void* take(std::size_t bytes) {
    void* data = nullptr;
    CudaError::check(cudaMalloc(&data, bytes));
    return data;
  }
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

  void finish() noexcept {
    if (memory_.size() + image_memory_.size() > kept_) clear();
  }

  template <typename Function>
  void run(int height, int width, const Function& function) {
    if (height <= 0 || width <= 0) return;
    const dim3 grid((width + block_width - 1) / block_width, (height + block_height - 1) / block_height);
    run_pixels<<<grid, dim3(block_width, block_height)>>>(function, height, width);
    CudaError::check(cudaGetLastError());
  }

  template <typename T>
  T* take(std::size_t count) {
    return memory_.take<T>(count);
  }
  template <typename T>
  T* zeros(std::size_t count) {
    T* result = memory_.take<T>(count);
    CudaError::check(cudaMemset(result, 0, count * sizeof(T)));
    return result;
  }
  template <typename T>
  const T* upload(const T* values, std::size_t count) {
    T* result = memory_.take<T>(count);
    CudaError::check(cudaMemcpy(result, values, count * sizeof(T), cudaMemcpyHostToDevice));
    return result;
  }
  void download(const std::uint8_t* from, std::size_t width, int height, std::uint8_t* to, std::size_t stride) {
    CudaError::check(
        cudaMemcpy2D(to, stride, from, width, width, static_cast<std::size_t>(height), cudaMemcpyDeviceToHost));
  }

  /// Image on the GPU.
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

  [[nodiscard]] auto mark() const noexcept { return memory_.mark(); }
  template <typename Mark>
  void release(Mark mark) noexcept {
    memory_.release(mark);
  }

  /// Neighboring tiles need the same images, so they stay as long as there is room.
  void start_tile() noexcept {
    if (image_bytes_ > image_budget_) forget_images();
  }
  void clear() noexcept {
    cudaDeviceSynchronize();
    memory_.clear();
    image_memory_.clear();
    forget_images();
  }

  [[nodiscard]] std::size_t free_memory() const noexcept { return free_; }

 private:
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

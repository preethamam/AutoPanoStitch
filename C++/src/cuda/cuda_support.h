#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>

namespace autopanostitch {

/// A failed call of the CUDA runtime.
class CudaError : public std::runtime_error {
 public:
  explicit CudaError(cudaError_t code)
      : std::runtime_error{std::string{"CUDA: "} + cudaGetErrorString(code)}, code_{code} {}

  [[nodiscard]] bool is_out_of_memory() const noexcept { return code_ == cudaErrorMemoryAllocation; }

  static void check(cudaError_t code) {
    if (code == cudaSuccess) return;
    cudaGetLastError();  // the next call starts without an error
    throw CudaError{code};
  }

 private:
  cudaError_t code_;
};

/// Memory of the current GPU. It keeps its size when less is requested.
template <typename T>
class CudaBuffer {
 public:
  CudaBuffer() = default;
  explicit CudaBuffer(std::size_t size) { reserve(size); }
  ~CudaBuffer() { cudaFree(data_); }
  CudaBuffer(CudaBuffer&& other) noexcept
      : data_{std::exchange(other.data_, nullptr)}, size_{std::exchange(other.size_, 0)} {}
  CudaBuffer& operator=(CudaBuffer&& other) noexcept {
    std::swap(data_, other.data_);
    std::swap(size_, other.size_);
    return *this;
  }
  CudaBuffer(const CudaBuffer&) = delete;
  CudaBuffer& operator=(const CudaBuffer&) = delete;

  /// Room for `size` values; the old contents are lost if the memory grows.
  T* reserve(std::size_t size) {
    if (size > size_) {
      cudaFree(std::exchange(data_, nullptr));
      size_ = 0;
      CudaError::check(cudaMalloc(&data_, size * sizeof(T)));
      size_ = size;
    }
    return data_;
  }

  void upload(const T* from, std::size_t count, std::size_t at = 0) {
    CudaError::check(cudaMemcpy(data_ + at, from, count * sizeof(T), cudaMemcpyHostToDevice));
  }
  void download(T* to, std::size_t count, std::size_t at = 0) const {
    CudaError::check(cudaMemcpy(to, data_ + at, count * sizeof(T), cudaMemcpyDeviceToHost));
  }

  [[nodiscard]] T* data() const noexcept { return data_; }
  [[nodiscard]] std::size_t size() const noexcept { return size_; }

 private:
  T* data_ = nullptr;
  std::size_t size_ = 0;
};

}  // namespace autopanostitch

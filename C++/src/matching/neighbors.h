#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "autopanostitch/image.h"

namespace autopanostitch {

/// The nearest descriptors of every descriptor, sorted by distance.
struct Neighbors {
  int k = 0;
  /// k indices per descriptor, -1 if fewer were found.
  std::vector<int> index{};
  /// Squared Euclidean distances, or Hamming distances.
  std::vector<float> distance{};
};

/// Descriptors of all images in one block of memory. Numbers have unit length.
class DescriptorPool {
 public:
  explicit DescriptorPool(const std::vector<Image>& images);

  [[nodiscard]] int count() const noexcept { return first_.back(); }
  [[nodiscard]] int length() const noexcept { return length_; }
  [[nodiscard]] bool is_binary() const noexcept { return is_binary_; }
  [[nodiscard]] int images() const noexcept { return static_cast<int>(first_.size()) - 1; }
  /// Index of the first descriptor of an image.
  [[nodiscard]] int first(int image) const noexcept { return first_[static_cast<std::size_t>(image)]; }
  [[nodiscard]] int count(int image) const noexcept { return first(image + 1) - first(image); }

  [[nodiscard]] const float* numbers(int descriptor) const noexcept {
    return numbers_.data() + static_cast<std::size_t>(descriptor) * static_cast<std::size_t>(length_);
  }
  [[nodiscard]] const std::uint8_t* bits(int descriptor) const noexcept {
    return bits_.data() + static_cast<std::size_t>(descriptor) * static_cast<std::size_t>(length_);
  }
  /// Bits padded with zeros to whole groups of 8 numbers of 32 bits, for the GPU.
  [[nodiscard]] std::vector<std::uint32_t> padded_bits(int& words) const;

 private:
  int length_ = 0;
  bool is_binary_ = false;
  std::vector<int> first_{0};
  std::vector<float> numbers_;
  std::vector<std::uint8_t> bits_;
};

/// Finds neighbors on the CPU by comparing everything, block by block.
class ExactSearch {
 public:
  struct Pair {
    std::vector<int> partner;
    std::vector<float> nearest;
    std::vector<float> second;
  };

  /// The k nearest binary descriptors of every descriptor of the pool.
  [[nodiscard]] static Neighbors hamming(const DescriptorPool& pool, int k);

  /// The same with squared Euclidean distances, for descriptors made of numbers.
  [[nodiscard]] static Neighbors euclidean(const DescriptorPool& pool, int k);

  /// The two nearest rows of b for each row of a, squared distances; `length` numbers per row.
  /// Without a second row its distance is infinite.
  [[nodiscard]] static Pair two_nearest(std::span<const float> a, std::span<const float> b, int length);

  /// The same with Hamming distances; a and b have `length` bytes per row.
  [[nodiscard]] static Pair two_nearest_bits(std::span<const std::uint8_t> a, std::span<const std::uint8_t> b,
                                             int length);

 private:
  /// Put a descriptor into a sorted list of k neighbors if it is closer than the last one.
  static void insert(int descriptor, float value, int k, int* index, float* distance) noexcept;
  [[nodiscard]] static int hamming_distance(const std::uint8_t* a, const std::uint8_t* b, int length) noexcept;
};

}  // namespace autopanostitch

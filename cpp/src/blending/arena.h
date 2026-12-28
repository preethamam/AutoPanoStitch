#pragma once

#include <algorithm>
#include <cstddef>
#include <vector>

namespace autopanostitch {

/// Memory that is taken and returned like a stack. `Source` allocates the large blocks:
/// it has the functions take(bytes) and give_back(pointer).
template <typename Source>
class Arena {
 public:
  /// Place in the stack.
  struct Mark {
    std::size_t block = 0;
    std::size_t used = 0;
  };

  /// `block_size` is the smallest size of a new block in bytes.
  /// @param block_size Smallest size of a block in bytes.
  explicit Arena(std::size_t block_size) : block_size_{block_size} {}
  ~Arena() { clear(); }
  Arena(const Arena&) = delete;
  Arena(Arena&&) = delete;
  Arena& operator=(const Arena&) = delete;
  Arena& operator=(Arena&&) = delete;

  /// Room for `count` values, aligned to 256 bytes; the memory is not cleared.
  /// @param count Number of values.
  /// @return Address of the memory; valid until release() or clear().
  template <typename T>
  [[nodiscard]] T* take(std::size_t count) {
    constexpr std::size_t alignment = 256;
    const std::size_t bytes = (count * sizeof(T) + alignment - 1) / alignment * alignment;
    while (top_.block < blocks_.size() && blocks_[top_.block].size - top_.used < bytes) top_ = {top_.block + 1, 0};
    if (top_.block == blocks_.size()) {
      const std::size_t size = std::max(bytes, block_size_);
      blocks_.push_back({nullptr, 0});
      try {
        blocks_.back() = {static_cast<char*>(Source::take(size)), size};
      } catch (...) {
        blocks_.pop_back();
        throw;
      }
    }
    char* result = blocks_[top_.block].data + top_.used;
    top_.used += bytes;
    return reinterpret_cast<T*>(result);
  }

  /// @return The current place, for release().
  [[nodiscard]] Mark mark() const noexcept { return top_; }
  /// Return everything that was taken after a mark.
  /// @param mark Place from mark().
  void release(Mark mark) noexcept { top_ = mark; }

  /// @return Bytes of all blocks.
  [[nodiscard]] std::size_t size() const noexcept {
    std::size_t sum = 0;
    for (const Block& block : blocks_) sum += block.size;
    return sum;
  }

  /// Give all blocks back.
  void clear() noexcept {
    for (const Block& block : blocks_) Source::give_back(block.data);
    blocks_.clear();
    top_ = {};
  }

 private:
  /// Memory from one call of Source::take().
  struct Block {
    char* data;
    std::size_t size;
  };

  std::size_t block_size_;
  std::vector<Block> blocks_;
  Mark top_;
};

}  // namespace autopanostitch

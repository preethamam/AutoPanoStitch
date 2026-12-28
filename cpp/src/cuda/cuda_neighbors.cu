#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstdint>
#include <limits>
#include <thread>

#include "cuda/cuda_neighbors.h"
#include "cuda/cuda_support.h"

namespace autopanostitch {
namespace {

/// Scalar product of descriptors made of numbers.
struct NumberProduct {
  using Value = float;
  using Four = float4;
  static constexpr int part = 32;  // numbers that are in the shared memory at the same time
  /// Add the product of two numbers.
  /// @param sum Sum so far.
  /// @param a Number of the first descriptor.
  /// @param b Number of the second descriptor.
  /// @return The new sum.
  static __device__ float add(float sum, float a, float b) { return fmaf(a, b, sum); }
};

/// Hamming distance with a negative sign, so that larger is more similar.
struct BitProduct {
  using Value = std::uint32_t;
  using Four = uint4;
  static constexpr int part = 8;
  /// Subtract the number of different bits.
  /// @param sum Sum so far.
  /// @param a 32 bits of the first descriptor.
  /// @param b 32 bits of the second descriptor.
  /// @return The new sum.
  static __device__ float add(float sum, std::uint32_t a, std::uint32_t b) {
    return sum - static_cast<float>(__popc(a ^ b));
  }
};

constexpr int tile = 128;  // rows and columns computed by one block of threads
constexpr int most_neighbors = 32;

/// Similarity of all rows of a and b. Each thread computes 8 x 4 values and keeps them in
/// registers, which needs few reads of the shared memory.
/// @param a First rows.
/// @param count_a Number of rows of a.
/// @param b Second rows.
/// @param count_b Number of rows of b.
/// @param length Values per row.
/// @param result Gets one line per row of a.
/// @param pitch Values from one line of the result to the next.
template <typename Product>
__global__ void compare_all(const typename Product::Value* a, int count_a, const typename Product::Value* b,
                            int count_b, int length, float* result, std::size_t pitch) {
  using Value = typename Product::Value;
  using Four = typename Product::Four;
  constexpr int part = Product::part;
  constexpr int threads = 512;
  __shared__ Four shared_a[part * tile / 4];
  __shared__ Four shared_b[part * tile / 4];
  auto* values_a = reinterpret_cast<Value*>(shared_a);
  auto* values_b = reinterpret_cast<Value*>(shared_b);
  const int first_a = static_cast<int>(blockIdx.y) * tile;
  const int first_b = static_cast<int>(blockIdx.x) * tile;
  const int thread = static_cast<int>(threadIdx.x);
  const int group_a = thread / 32;  // 16 groups of 8 rows
  const int group_b = thread % 32;  // 32 groups of 4 columns

  float sum[8][4];
#pragma unroll
  for (int i = 0; i < 8; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j) sum[i][j] = 0;

  for (int first = 0; first < length; first += part) {
    __syncthreads();
    for (int e = thread; e < part * tile; e += threads) {
      const int row = e / part;
      const int d = e % part;
      values_a[d * tile + row] =
          first_a + row < count_a ? a[static_cast<std::size_t>(first_a + row) * length + first + d] : Value{};
      values_b[d * tile + row] =
          first_b + row < count_b ? b[static_cast<std::size_t>(first_b + row) * length + first + d] : Value{};
    }
    __syncthreads();
#pragma unroll 8
    for (int d = 0; d < part; ++d) {
      const Four a0 = shared_a[d * (tile / 4) + 2 * group_a];
      const Four a1 = shared_a[d * (tile / 4) + 2 * group_a + 1];
      const Four b0 = shared_b[d * (tile / 4) + group_b];
      const Value left[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
      const Value right[4] = {b0.x, b0.y, b0.z, b0.w};
#pragma unroll
      for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) sum[i][j] = Product::add(sum[i][j], left[i], right[j]);
    }
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float* row = result + static_cast<std::size_t>(first_a + 8 * group_a + i) * pitch + first_b + 4 * group_b;
#pragma unroll
    for (int j = 0; j < 4; ++j) row[j] = sum[i][j];
  }
}

/// Merges one part of the similarities into the lists of the k most similar rows. Equal
/// values are sorted by index, so the order of the parts does not matter.
/// @param similarity First similarity of this part.
/// @param query_step Distance in memory between two queries.
/// @param row_step Distance in memory between two candidates.
/// @param queries Number of rows whose neighbors are wanted.
/// @param rows Number of candidates.
/// @param first_row Index of the first candidate.
/// @param k Length of the lists.
/// @param best Similarities of the lists; changed.
/// @param index Indices of the lists; changed.
/// @param list_step Distance in memory between two entries of a list.
__global__ void select_best(const float* similarity, std::size_t query_step, std::size_t row_step, int queries,
                            int rows, int first_row, int k, float* best, int* index, std::size_t list_step) {
  const std::size_t q = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (q >= static_cast<std::size_t>(queries)) return;
  float value[most_neighbors];
  int at[most_neighbors];
  for (int n = 0; n < k; ++n) {
    value[n] = best[n * list_step + q];
    at[n] = index[n * list_step + q];
  }
  float worst = value[k - 1];
  int worst_at = at[k - 1];
  const float* from = similarity + q * query_step;
  for (int r = 0; r < rows; ++r, from += row_step) {
    // Four values at once: most of them are too small
    if (r % 4 == 0 && r + 4 <= rows) {
      const float largest = fmaxf(fmaxf(from[0], from[row_step]), fmaxf(from[2 * row_step], from[3 * row_step]));
      if (largest < worst) {
        r += 3;
        from += 3 * row_step;
        continue;
      }
    }
    const float candidate = *from;
    if (candidate < worst || (candidate == worst && first_row + r > worst_at)) continue;
    int n = k - 1;
    for (; n > 0 && (value[n - 1] < candidate || (value[n - 1] == candidate && at[n - 1] > first_row + r)); --n) {
      value[n] = value[n - 1];
      at[n] = at[n - 1];
    }
    value[n] = candidate;
    at[n] = first_row + r;
    worst = value[k - 1];
    worst_at = at[k - 1];
  }
  for (int n = 0; n < k; ++n) {
    best[n * list_step + q] = value[n];
    index[n * list_step + q] = at[n];
  }
}

/// Lists of the k most similar rows on one GPU.
class BestLists {
 public:
  /// Lists for `queries` rows.
  /// @param k Length of each list.
  /// @param queries Number of lists.
  BestLists(int k, std::size_t queries) : k_{k}, step_{queries}, value_(k * queries), index_(k * queries) {}

  /// Start again with empty lists.
  void clear() {
    const std::vector<float> value(static_cast<std::size_t>(k_) * step_, -std::numeric_limits<float>::infinity());
    const std::vector<int> index(value.size(), INT_MAX);
    value_.upload(value.data(), value.size());
    index_.upload(index.data(), index.size());
  }

  /// Compare some rows with new candidates; the steps are the distances in memory between two rows and two candidates.
  /// @param similarity First similarity.
  /// @param query_step Distance in memory between two queries.
  /// @param row_step Distance in memory between two candidates.
  /// @param first_query Index of the first query.
  /// @param queries Number of queries.
  /// @param first_row Index of the first candidate.
  /// @param rows Number of candidates.
  void add(const float* similarity, std::size_t query_step, std::size_t row_step, int first_query, int queries,
           int first_row, int rows) {
    select_best<<<(queries + 63) / 64, 64>>>(similarity, query_step, row_step, queries, rows, first_row, k_,
                                             value_.data() + first_query, index_.data() + first_query, step_);
    CudaError::check(cudaGetLastError());
  }

  /// Copy the lists from the GPU.
  /// @param value Gets the similarities: all first entries, then all second ones.
  /// @param index Gets the indices in the same order.
  void download(std::vector<float>& value, std::vector<int>& index) const {
    value.resize(static_cast<std::size_t>(k_) * step_);
    index.resize(value.size());
    value_.download(value.data(), value.size());
    index_.download(index.data(), index.size());
  }

 private:
  int k_;
  std::size_t step_;
  CudaBuffer<float> value_;
  CudaBuffer<int> index_;
};

/// Descriptors of the pool on one GPU.
template <typename Product>
class ComparisonJob {
 public:
  using Value = typename Product::Value;

  /// Uploads all descriptors.
  /// @param values Descriptors one after another.
  /// @param count Number of descriptors.
  /// @param length Values per descriptor.
  ComparisonJob(const Value* values, int count, int length)
      : length_{length}, values_(static_cast<std::size_t>(count) * length) {
    values_.upload(values, static_cast<std::size_t>(count) * length);
  }

  /// Similarities of two ranges of rows; the result has pitch(count_b) values per row.
  /// @param first_a First row of the first range.
  /// @param count_a Number of its rows.
  /// @param first_b First row of the second range.
  /// @param count_b Number of its rows.
  /// @return Address on the GPU; valid until the next call.
  const float* compare(int first_a, int count_a, int first_b, int count_b) {
    const std::size_t rows = pitch(count_a);
    float* result = result_.reserve(rows * pitch(count_b));
    const Value* all = values_.data();
    compare_all<Product><<<dim3((count_b + tile - 1) / tile, (count_a + tile - 1) / tile), 512>>>(
        all + static_cast<std::size_t>(first_a) * length_, count_a, all + static_cast<std::size_t>(first_b) * length_,
        count_b, length_, result, pitch(count_b));
    CudaError::check(cudaGetLastError());
    return result;
  }

  /// Number of rows, rounded up to whole tiles.
  /// @param count Number of rows.
  /// @return The next multiple of `tile`.
  [[nodiscard]] static std::size_t pitch(int count) {
    return static_cast<std::size_t>((count + tile - 1) / tile) * tile;
  }

 private:
  int length_;
  CudaBuffer<Value> values_;
  CudaBuffer<float> result_;
};

/// Runs a job on several GPUs, one thread each; false if one of them fails.
/// @param devices The GPUs.
/// @param count Number of GPUs to use.
/// @param job Function that gets the position of its GPU.
/// @return Whether all of them finished.
template <typename Job>
bool run_on(const DevicePool& devices, std::size_t count, const Job& job) {
  std::atomic<bool> is_done{true};
  {
    std::vector<std::jthread> threads;
    for (std::size_t d = 0; d < count; ++d) {
      threads.emplace_back([&, d] {
        const auto lock = devices.reserve(d);
        try {
          CudaError::check(cudaSetDevice(devices.devices()[d].index));
          job(d);
        } catch (const std::exception&) {
          is_done = false;
        }
      });
    }
  }
  return is_done;
}

constexpr int side = 16384;  // rows compared at once

/// The k most similar descriptors of each one, block by block on all GPUs; nothing if a GPU fails.
/// @param values Descriptors one after another.
/// @param count Number of descriptors.
/// @param length Values per descriptor.
/// @param k Neighbors per descriptor.
/// @param devices The GPUs.
/// @return The neighbors, sorted by distance.
template <typename Product>
std::optional<Neighbors> search_all(const typename Product::Value* values, int count, int length, int k,
                                    const DevicePool& devices) {
  std::vector<std::pair<int, int>> parts;  // each pair of blocks is compared once and used for both
  const int blocks = (count + side - 1) / side;
  for (int a = 0; a < blocks; ++a)
    for (int b = a; b < blocks; ++b) parts.emplace_back(a, b);
  const std::size_t gpus = std::min(devices.devices().size(), 1 + parts.size() / 8);  // 8 parts take about 0.1 s
  std::vector<std::vector<float>> best(gpus);
  std::vector<std::vector<int>> index(gpus);
  std::atomic<std::size_t> next{0};

  const bool is_done = run_on(devices, gpus, [&](std::size_t d) {
    ComparisonJob<Product> job{values, count, length};
    BestLists lists{k, static_cast<std::size_t>(count)};
    lists.clear();
    for (std::size_t p = next++; p < parts.size(); p = next++) {
      const auto [a, b] = parts[p];
      const int rows = std::min(side, count - a * side);
      const int columns = std::min(side, count - b * side);
      const float* similarity = job.compare(a * side, rows, b * side, columns);
      const std::size_t pitch = job.pitch(columns);
      lists.add(similarity, pitch, 1, a * side, rows, b * side, columns);
      if (a != b) lists.add(similarity, 1, pitch, b * side, columns, a * side, rows);
    }
    lists.download(best[d], index[d]);
  });
  if (!is_done) return std::nullopt;

  Neighbors result{k, {}, {}};
  result.index.resize(static_cast<std::size_t>(count) * k);
  result.distance.resize(result.index.size());
  const auto step = static_cast<std::size_t>(count);
  std::vector<int> used(gpus);
  for (std::size_t q = 0; q < step; ++q) {
    std::fill(used.begin(), used.end(), 0);
    for (int n = 0; n < k; ++n) {
      std::size_t from = 0;  // GPU with the best remaining entry
      float value = -std::numeric_limits<float>::infinity();
      int at = INT_MAX;
      for (std::size_t d = 0; d < gpus; ++d) {
        if (used[d] == k) continue;
        const std::size_t entry = static_cast<std::size_t>(used[d]) * step + q;
        if (best[d][entry] > value || (best[d][entry] == value && index[d][entry] < at)) {
          from = d;
          value = best[d][entry];
          at = index[d][entry];
        }
      }
      ++used[from];
      const std::size_t to = q * k + n;
      result.index[to] = at == INT_MAX ? -1 : at;
      result.distance[to] = std::is_same_v<Product, NumberProduct> ? std::max(2 - 2 * value, 0.0F) : -value;
    }
  }
  return result;
}

}  // namespace

std::optional<Neighbors> CudaNeighbors::search(const DescriptorPool& pool, int k, const DevicePool& devices) {
  if (devices.empty() || pool.count() == 0 || k > most_neighbors) return std::nullopt;
  if (pool.is_binary()) {
    int words = 0;
    const std::vector<std::uint32_t> bits = pool.padded_bits(words);
    return search_all<BitProduct>(bits.data(), pool.count(), words, k, devices);
  }
  if (pool.length() % NumberProduct::part != 0) return std::nullopt;
  return search_all<NumberProduct>(pool.numbers(0), pool.count(), pool.length(), k, devices);
}

std::optional<std::vector<CudaNeighbors::PairResult>> CudaNeighbors::compare(const DescriptorPool& pool,
                                                                             std::span<const std::pair<int, int>> pairs,
                                                                             const DevicePool& devices) {
  if (devices.empty() || pool.is_binary() || pool.count() == 0 || pool.length() % NumberProduct::part != 0)
    return std::nullopt;
  std::vector<PairResult> results(pairs.size());
  int most = 0;
  for (int i = 0; i < pool.images(); ++i) most = std::max(most, pool.count(i));
  const std::size_t gpus = std::min(devices.devices().size(), 1 + pairs.size() / 200);
  std::atomic<std::size_t> next{0};

  const bool is_done = run_on(devices, gpus, [&](std::size_t) {
    ComparisonJob<NumberProduct> job{pool.numbers(0), pool.count(), pool.length()};
    BestLists rows{2, static_cast<std::size_t>(most)};
    BestLists columns{1, static_cast<std::size_t>(most)};
    std::vector<float> value;
    std::vector<int> index;
    for (std::size_t p = next++; p < pairs.size(); p = next++) {
      const auto [i, j] = pairs[p];
      const int count_i = pool.count(i);
      const int count_j = pool.count(j);
      if (count_i == 0 || count_j == 0) continue;
      rows.clear();
      columns.clear();
      for (int first_i = 0; first_i < count_i; first_i += side) {
        for (int first_j = 0; first_j < count_j; first_j += side) {
          const int part_i = std::min(side, count_i - first_i);
          const int part_j = std::min(side, count_j - first_j);
          const float* similarity = job.compare(pool.first(i) + first_i, part_i, pool.first(j) + first_j, part_j);
          const std::size_t pitch = job.pitch(part_j);
          rows.add(similarity, pitch, 1, first_i, part_i, first_j, part_j);
          columns.add(similarity, 1, pitch, first_j, part_j, first_i, part_i);
        }
      }
      PairResult& result = results[p];
      rows.download(value, index);
      result.found.partner.assign(index.begin(), index.begin() + count_i);
      for (int row = 0; row < count_i; ++row) {
        result.found.nearest.push_back(std::max(2 - 2 * value[row], 0.0F));
        result.found.second.push_back(std::max(2 - 2 * value[most + row], 0.0F));  // infinite without a second one
      }
      columns.download(value, index);
      result.best_of_second.assign(index.begin(), index.begin() + count_j);
    }
  });
  if (!is_done) return std::nullopt;
  return results;
}

}  // namespace autopanostitch

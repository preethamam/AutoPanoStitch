// Search for the nearest descriptors by comparing all of them.
namespace {

/// Scalar product of descriptors made of numbers.
struct NumberProduct {
  using Value = float;
  using Four = float4;
  static constexpr int part = 32;  // numbers that are in the shared memory at the same time
  static __device__ float add(float sum, float a, float b) { return fmaf(a, b, sum); }
};

/// Hamming distance with a negative sign, so that larger is more similar.
struct BitProduct {
  using Value = unsigned int;
  using Four = uint4;
  static constexpr int part = 8;
  static __device__ float add(float sum, unsigned int a, unsigned int b) {
    return sum - static_cast<float>(__popc(a ^ b));
  }
};

constexpr int tile = 128;  // rows and columns computed by one block of threads
constexpr int most_neighbors = 32;

/// Each thread computes 8 x 4 values and keeps them in registers, which needs few reads of
/// the shared memory.
template <typename Product>
__device__ __forceinline__ void compare_all(const typename Product::Value* a, int count_a,
                                            const typename Product::Value* b, int count_b, int length, float* result,
                                            long long pitch, typename Product::Four* shared_a,
                                            typename Product::Four* shared_b) {
  using Value = typename Product::Value;
  using Four = typename Product::Four;
  constexpr int part = Product::part;
  constexpr int threads = 512;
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
          first_a + row < count_a ? a[static_cast<long long>(first_a + row) * length + first + d] : Value{};
      values_b[d * tile + row] =
          first_b + row < count_b ? b[static_cast<long long>(first_b + row) * length + first + d] : Value{};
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
    float* row = result + static_cast<long long>(first_a + 8 * group_a + i) * pitch + first_b + 4 * group_b;
#pragma unroll
    for (int j = 0; j < 4; ++j) row[j] = sum[i][j];
  }
}

}  // namespace

/// Similarity of all rows of a and b.
extern "C" __global__ void compare_numbers(const float* a, int count_a, const float* b, int count_b, int length,
                                           float* result, long long pitch) {
  __shared__ float4 shared_a[NumberProduct::part * tile / 4];
  __shared__ float4 shared_b[NumberProduct::part * tile / 4];
  compare_all<NumberProduct>(a, count_a, b, count_b, length, result, pitch, shared_a, shared_b);
}

extern "C" __global__ void compare_bits(const unsigned int* a, int count_a, const unsigned int* b, int count_b,
                                        int length, float* result, long long pitch) {
  __shared__ uint4 shared_a[BitProduct::part * tile / 4];
  __shared__ uint4 shared_b[BitProduct::part * tile / 4];
  compare_all<BitProduct>(a, count_a, b, count_b, length, result, pitch, shared_a, shared_b);
}

/// Merges one part of the similarities into the lists of the k most similar rows. Equal
/// values are sorted by index, so the order of the parts does not matter.
extern "C" __global__ void select_best(const float* similarity, long long query_step, long long row_step, int queries,
                                       int rows, int first_row, int k, float* best, int* index, long long list_step) {
  const long long q = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x;
  if (q >= queries) return;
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

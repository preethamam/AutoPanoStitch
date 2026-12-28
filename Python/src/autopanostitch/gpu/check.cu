// Shows whether a GPU works.
extern "C" __global__ void write_squares(int* values, int count) {
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i < count) values[i] = i * i;
}

#include "inkling_pack.cuh"

// Each worker reads one full quantization block, retaining it through the row
// maximum.
template <int Threads>
__global__ void register_pack(const __nv_bfloat16 *x, uint8_t *q,
                              uint8_t *scales, float *gain, int blocks) {
  __shared__ float warp_max[Threads / 32];
  const int tid = threadIdx.x;
  const size_t index = size_t(blockIdx.x) * blocks + tid;
  alignas(16) __nv_bfloat16 input[16];
  float values[16], amax = 0.f;
  if (tid < blocks) {
    const uint4 *src = reinterpret_cast<const uint4 *>(x + 16 * index);
    auto dst = reinterpret_cast<uint4 *>(input);
    dst[0] = src[0];
    dst[1] = src[1];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      values[j] = float(input[j]);
      amax = fmaxf(amax, fabsf(values[j]));
    }
  }
  float reduced = amax;
#pragma unroll
  for (int step = 16; step; step /= 2)
    reduced = fmaxf(reduced, __shfl_xor_sync(0xffffffff, reduced, step));
  if (tid % 32 == 0)
    warp_max[tid / 32] = reduced;
  __syncthreads();
  float row_max = 0.f;
#pragma unroll
  for (int j = 0; j < Threads / 32; ++j)
    row_max = fmaxf(row_max, warp_max[j]);
  const float g = fmaxf(row_max, 1.e-20f) / 2688.f;
  if (tid == 0)
    gain[blockIdx.x] = g;
  if (tid >= blocks)
    return;
  alignas(8) uint8_t codes[8];
  uint8_t scale;
  select_token_block(values, amax, g, codes, scale);
  scales[index] = scale;
  unsigned long long packed;
  memcpy(&packed, codes, sizeof(packed));
  reinterpret_cast<unsigned long long *>(q)[index] = packed;
}

extern "C" int pack_token_blocks(const __nv_bfloat16 *x, uint8_t *q, uint8_t *s,
                                 float *g, int rows, int cols,
                                 cudaStream_t stream) {
  if (!x || !q || !s || !g || rows < 1 || cols < 16 || cols > 4096 ||
      cols % 16 || reinterpret_cast<uintptr_t>(x) % 16 ||
      reinterpret_cast<uintptr_t>(q) % 8)
    return cudaErrorInvalidValue;
  const int blocks = cols / 16;
  if (blocks <= 32)
    register_pack<32><<<rows, 32, 0, stream>>>(x, q, s, g, blocks);
  else if (blocks <= 64)
    register_pack<64><<<rows, 64, 0, stream>>>(x, q, s, g, blocks);
  else if (blocks <= 128)
    register_pack<128><<<rows, 128, 0, stream>>>(x, q, s, g, blocks);
  else
    register_pack<256><<<rows, 256, 0, stream>>>(x, q, s, g, blocks);
  return cudaGetLastError();
}

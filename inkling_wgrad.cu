#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

// Keep cuBLAS's 128-row FP32 partials in registers and add each partial
// in expert tile order. Each warp shares a wide feature across several ranks.
template <int WidthTile, int Threads, int Depth, bool Transposed>
__global__ void ordered_wgrad(const __nv_bfloat16 *wide,
                              const __nv_bfloat16 *narrow, const int *ends,
                              const int *bounds, __nv_bfloat16 *out,
                              int width) {
  constexpr int groups = Threads / WidthTile;
  constexpr int ranks = 16 / groups;
  __shared__ float sw[Depth][WidthTile];
  __shared__ float sn[Depth][16];
  const int expert = blockIdx.y;
  const int begin = expert ? ends[expert - 1] : 0;
  const int stop = ends[expert];
  const int tile0 = bounds[expert];
  const int column0 = blockIdx.x * WidthTile;
  const int tid = threadIdx.x;
  const int col = tid % WidthTile;
  const int rank0 = tid / WidthTile * ranks;
  float total[ranks] = {};
  for (int tile = 0; tile * 128 < stop - begin; ++tile) {
    float partial[ranks] = {};
    for (int sub = 0; sub < 128; sub += Depth) {
      const int start = begin + tile * 128 + sub;
      for (int i = tid; i < Depth * WidthTile; i += Threads) {
        const int row = i / WidthTile, c = i % WidthTile;
        sw[row][c] =
            start + row < stop && column0 + c < width
                ? float(wide[int64_t(start + row) * width + column0 + c])
                : 0.0f;
      }
      for (int i = tid; i < Depth * 16; i += Threads) {
        const int row = i / 16;
        sn[row][i % 16] =
            start + row < stop
                ? float(narrow[int64_t((tile0 + tile) * 128 + sub) * 16 + i])
                : 0.0f;
      }
      __syncthreads();
#pragma unroll
      for (int i = 0; i < Depth; ++i) {
        const float w = sw[i][col];
#pragma unroll
        for (int j = 0; j < ranks; ++j)
          partial[j] = __fmaf_rn(w, sn[i][rank0 + j], partial[j]);
      }
      __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < ranks; ++j)
      total[j] = __fadd_rn(total[j], partial[j]);
  }
  if (column0 + col < width) {
    out += int64_t(expert) * width * 16;
#pragma unroll
    for (int j = 0; j < ranks; ++j) {
      const int elem = Transposed ? (rank0 + j) * width + column0 + col
                                  : (column0 + col) * 16 + rank0 + j;
      out[elem] = __float2bfloat16_rn(total[j]);
    }
  }
}

template <int C, int T, int D>
void launch(const __nv_bfloat16 *wide, const __nv_bfloat16 *narrow,
            const int *ends, const int *bounds, __nv_bfloat16 *out, int experts,
            int width, bool transposed, cudaStream_t stream) {
  dim3 grid((width + C - 1) / C, experts);
  if (transposed)
    ordered_wgrad<C, T, D, true>
        <<<grid, T, 0, stream>>>(wide, narrow, ends, bounds, out, width);
  else
    ordered_wgrad<C, T, D, false>
        <<<grid, T, 0, stream>>>(wide, narrow, ends, bounds, out, width);
}

extern "C" int inkling_wgrad(const __nv_bfloat16 *wide,
                             const __nv_bfloat16 *narrow, const int *ends,
                             const int *bounds, __nv_bfloat16 *out, int experts,
                             int width, int transposed, int tuning,
                             cudaStream_t stream) {
  if (experts <= 0 || experts > 65535 || width <= 0)
    return cudaErrorInvalidValue;
  using Launcher = decltype(&launch<64, 128, 16>);
  const Launcher candidates[] = {launch<32, 128, 16>, launch<64, 128, 16>,
                                 launch<64, 256, 16>, launch<128, 256, 16>,
                                 launch<64, 128, 32>, launch<128, 128, 16>};
  if (tuning < 0 || tuning >= int(sizeof(candidates) / sizeof(candidates[0])))
    return cudaErrorInvalidValue;
  candidates[tuning](wide, narrow, ends, bounds, out, experts, width,
                     transposed, stream);
  return cudaGetLastError();
}

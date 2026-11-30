#pragma once
#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <stdint.h>

struct LinearTokenScale {
  __device__ size_t operator()(size_t row, int block, int cols) const {
    return row * (cols / 16) + block;
  }
};

// Both activation packers select exactly the same E2M1 payload and E4M3 scale.
__device__ inline void select_token_block(const float (&values)[16], float amax,
                                          float g, uint8_t (&best_codes)[8],
                                          uint8_t &best_scale) {
  best_scale = 0;
  float best_error = CUDART_INF_F;
#pragma unroll
  for (int choice = 0; choice < 2; ++choice) {
    __nv_fp8_e4m3 s(fminf(448.f, amax / ((choice ? 4.f : 6.f) * g)));
    const float effective = float(s) * g;
    const float inv = effective > 0.f ? 1.f / effective : 0.f;
    uint8_t codes[8];
    float error = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      float2 pair = make_float2(values[2 * j] * inv, values[2 * j + 1] * inv);
      codes[j] = __nv_cvt_float2_to_fp4x2(pair, __NV_E2M1, cudaRoundNearest);
      __half2 decoded = __nv_cvt_fp4x2_to_halfraw2(codes[j], __NV_E2M1);
      float2 v = __half22float2(decoded);
      error += fabsf(v.x * effective - values[2 * j]) +
               fabsf(v.y * effective - values[2 * j + 1]);
    }
    if (error < best_error) {
      best_error = error;
      best_scale = s.__x;
#pragma unroll
      for (int j = 0; j < 8; ++j)
        best_codes[j] = codes[j];
    }
  }
}

// One CTA per token makes the outer scale independent of the batch, expert
// load and future positions. Each worker selects the lower-MAE E4M3 block
// scale produced by mapping the maximum of its 16 values to four or six.
template <int routes, class ScaleLayout>
__global__ void pack_token_46(const __nv_bfloat16 *x, uint8_t *payload,
                              uint8_t *scales, float *outer, int cols,
                              const int64_t *restore, ScaleLayout layout) {
  constexpr int threads = 128;
  __shared__ float maxima[threads];
  const int tid = threadIdx.x, row = blockIdx.x;
  const size_t offset = static_cast<size_t>(row) * cols;
  x += offset;
  float local = 0.f;
  for (int j = tid; j < cols; j += threads)
    local = fmaxf(local, fabsf(float(x[j])));
  maxima[tid] = local;
  __syncthreads();
  for (int stride = threads / 2; stride; stride /= 2) {
    if (tid < stride)
      maxima[tid] = fmaxf(maxima[tid], maxima[tid + stride]);
    __syncthreads();
  }
  const float g = fmaxf(maxima[0], 1.e-20f) / 2688.f;
  size_t dest[routes];
#pragma unroll
  for (int route = 0; route < routes; ++route) {
    if constexpr (routes == 1)
      dest[route] = row;
    else
      dest[route] = restore[size_t(row) * routes + route];
    if (tid == 0 && dest[route] < size_t(gridDim.x) * routes)
      outer[dest[route]] = g;
  }
  for (int block = tid; block < cols / 16; block += threads) {
    float values[16], amax = 0.f;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      values[j] = float(x[16 * block + j]);
      amax = fmaxf(amax, fabsf(values[j]));
    }
    uint8_t best_codes[8], best_scale;
    select_token_block(values, amax, g, best_codes, best_scale);
#pragma unroll
    for (int route = 0; route < routes; ++route) {
      if constexpr (routes > 1)
        if (dest[route] >= size_t(gridDim.x) * routes)
          continue;
      const size_t pos = dest[route] * (cols / 16) + block;
      scales[layout(dest[route], block, cols)] = best_scale;
#pragma unroll
      for (int j = 0; j < 8; ++j)
        payload[8 * pos + j] = best_codes[j];
    }
  }
}

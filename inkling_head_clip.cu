#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

// Match the contiguous ATen reduction tree. Width 128 uses four consecutive
// FP32 values per lane. Two independent 16-lane reductions fit in each warp
// at width 16. Every output row has its own frozen scale vector by head.
template <int Width, class T, bool Backward>
__global__ void clip_heads(const T *x, const float *weight, const T *dy, T *out,
                           int rows, int heads, float threshold) {
  constexpr int values = Width == 128 ? 4 : 1;
  constexpr int lanes = Width / values;
  const int row = (blockIdx.x * blockDim.x + threadIdx.x) / lanes;
  const int lane = threadIdx.x % lanes;
  // Keep all lanes live for shuffles in the final partial block.
  const int64_t start = int64_t(row) * Width + lane * values;
  const int wi = (row % heads) * Width + lane * values;
  float z[values], scale[values], grad[values];
  float sum = 0.f, dot = 0.f;
#pragma unroll
  for (int j = 0; j < values; ++j) {
    scale[j] = weight[wi + j];
    z[j] = row < rows ? __fmul_rn(float(x[start + j]), scale[j]) : 0.f;
    sum = __fadd_rn(sum, __fmul_rn(z[j], z[j]));
    if constexpr (Backward) {
      grad[j] = row < rows ? float(dy[start + j]) : 0.f;
      dot = __fadd_rn(dot, __fmul_rn(grad[j], z[j]));
    }
  }
#pragma unroll
  for (int offset = lanes / 2; offset; offset /= 2) {
    sum = __fadd_rn(sum, __shfl_down_sync(0xffffffffu, sum, offset, lanes));
    if constexpr (Backward)
      dot = __fadd_rn(dot, __shfl_down_sync(0xffffffffu, dot, offset, lanes));
  }
  const float norm = __fsqrt_rn(__shfl_sync(0xffffffffu, sum, 0, lanes));
  const float inv = __fdiv_rn(1.f, __fadd_rn(norm, 1.e-6f));
  const float ratio = __fmul_rn(inv, threshold);
  const float gain = ratio > 1.f ? 1.f : ratio;
  float dn = 0.f;
  if constexpr (Backward) {
    dot = __shfl_sync(0xffffffffu, dot, 0, lanes);
    const float d_inv = __fmul_rn(ratio <= 1.f ? dot : 0.f, threshold);
    dn = __fmul_rn(-d_inv, __fmul_rn(inv, inv));
  }
  if (row >= rows)
    return;
#pragma unroll
  for (int j = 0; j < values; ++j) {
    float value;
    if constexpr (Backward) {
      const float unit = norm == 0.f ? 0.f : __fdiv_rn(z[j], norm);
      const float dz = __fadd_rn(__fmul_rn(grad[j], gain), __fmul_rn(dn, unit));
      value = __fmul_rn(dz, scale[j]);
    } else {
      value = __fmul_rn(z[j], gain);
    }
    out[start + j] = T(value);
  }
}

template <int Width, class T>
void launch(const void *x, const float *scale, const void *dy, void *out,
            int rows, int heads, float threshold, cudaStream_t stream) {
  constexpr int rows_per_cta = Width == 128 ? 4 : 8;
  const int blocks = (rows + rows_per_cta - 1) / rows_per_cta;
  if (dy)
    clip_heads<Width, T, true><<<blocks, 128, 0, stream>>>(
        static_cast<const T *>(x), scale, static_cast<const T *>(dy),
        static_cast<T *>(out), rows, heads, threshold);
  else
    clip_heads<Width, T, false><<<blocks, 128, 0, stream>>>(
        static_cast<const T *>(x), scale, nullptr, static_cast<T *>(out), rows,
        heads, threshold);
}

extern "C" int inkling_clip_heads(const void *x, const float *weight,
                                  const void *dy, void *out, int rows,
                                  int heads, int width, int bf16,
                                  float threshold, cudaStream_t stream) {
  if (!x || !weight || !out || rows < 1 || heads < 1 || rows % heads ||
      (width != 16 && width != 128))
    return cudaErrorInvalidValue;
  if (width == 16) {
    if (bf16)
      launch<16, __nv_bfloat16>(x, weight, dy, out, rows, heads, threshold,
                                stream);
    else
      launch<16, float>(x, weight, dy, out, rows, heads, threshold, stream);
  } else {
    if (bf16)
      launch<128, __nv_bfloat16>(x, weight, dy, out, rows, heads, threshold,
                                 stream);
    else
      launch<128, float>(x, weight, dy, out, rows, heads, threshold, stream);
  }
  return cudaGetLastError();
}

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

// Compute the sorted value gradient and the router's FP32 dot product in one
// visit. The reduction order matches ATen's contiguous 2304-column row sum.
template <class Upstream, class Weight>
__global__ void route_grad(const __nv_bfloat16 *values, const int64_t *restore,
                           const Weight *weights, const Upstream *upstream,
                           __nv_bfloat16 *dv, Weight *dw) {
  constexpr int width = 2304;
  __shared__ float partial[32];
  const int a = blockIdx.x, t = threadIdx.x;
  const int64_t row = restore[a] * width;
  const int64_t token = int64_t(a / 8) * width;
  const float weight = float(weights[a]);
  float sum = 0.f;
#pragma unroll
  for (int i = t; i < width; i += 128) {
    const float g = float(upstream[token + i]);
    const float v = float(values[row + i]);
    dv[row + i] = __float2bfloat16_rn(__fmul_rn(g, weight));
    sum = __fadd_rn(sum, __fmul_rn(g, v));
  }
  const float s1 = __shfl_down_sync(0xffffffffu, sum, 1);
  const float s2 = __shfl_down_sync(0xffffffffu, sum, 2);
  const float s3 = __shfl_down_sync(0xffffffffu, sum, 3);
  if (t % 4 == 0)
    partial[t / 4] = __fadd_rn(__fadd_rn(__fadd_rn(sum, s1), s2), s3);
  __syncthreads();
  if (t < 32) {
    float result = partial[t];
#pragma unroll
    for (int step = 16; step; step /= 2)
      result = __fadd_rn(result, __shfl_down_sync(0xffffffffu, result, step));
    if (!t)
      dw[a] = Weight(result);
  }
}

template <class G, class W>
void launch(const void *v, const int64_t *order, const void *weights,
            const void *dy, void *dv, void *dw, int rows, cudaStream_t stream) {
  route_grad<<<rows, 128, 0, stream>>>(
      static_cast<const __nv_bfloat16 *>(v), order,
      static_cast<const W *>(weights), static_cast<const G *>(dy),
      static_cast<__nv_bfloat16 *>(dv), static_cast<W *>(dw));
}

extern "C" int inkling_route_grad(const void *v, const int64_t *order,
                                  const void *weights, const void *dy, void *dv,
                                  void *dw, int rows, int bf_dy, int bf_w,
                                  cudaStream_t stream) {
  using bf = __nv_bfloat16;
  if (rows <= 0 || rows % 8)
    return cudaErrorInvalidValue;
  const auto fn = bf_dy ? (bf_w ? launch<bf, bf> : launch<bf, float>)
                        : (bf_w ? launch<float, bf> : launch<float, float>);
  fn(v, order, weights, dy, dv, dw, rows, stream);
  return cudaGetLastError();
}

#include <cmath>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

using bf = __nv_bfloat16;
struct Strides {
  int64_t b, h, q, k;
};
__device__ inline int64_t row_offset(int b, int h, int q, Strides s) {
  return b * s.b + h * s.h + q * s.q;
}
template <class M>
__device__ inline float apply_mask(float x, const M *mask, int64_t pos) {
  if (!mask)
    return x;
  float v = __fadd_rn(x, float(mask[pos]));
  if constexpr (sizeof(M) == sizeof(bf))
    return float(__float2bfloat16_rn(v));
  return v;
}

// Four independent 513-entry softmax rows per CTA. Keep the same lane-local
// accumulation and descending XOR reductions as ATen's persistent softmax.
template <class M, bool Backward, bool Reverse>
__global__ void
sink_rows(const bf *scores, const bf *bias, const M *mask, const bf *sinks,
          const bf *dy, bf *pre, float *stats, bf *output, bf *db, bf *dk,
          int rows, int heads, int queries, float scale, Strides bs, Strides ms,
          Strides ss, Strides ds, const int64_t *distance, int64_t qstride) {
  const int row = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
  if (row >= rows)
    return;
  const int q = row % queries, h = row / queries % heads,
            b = row / (queries * heads);
  const int64_t offset = int64_t(row) * 512;
  const int64_t mask_row = row_offset(b, h, q, ms);
  const int64_t first = Reverse ? distance[int64_t(q) * qstride] : 0;
  float values[16], gradients[16];
  if constexpr (!Backward) {
    const int64_t bias_row = row_offset(b, h, q, bs);
    float mx = -INFINITY;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      int c = i * 32 + lane;
      bf scaled = __float2bfloat16_rn(float(scores[offset + c]) * scale);
      const int64_t column = Reverse ? first - c : c;
      float bias_value = (!Reverse || (column >= 0 && column < 512))
                             ? float(bias[bias_row + column * bs.k])
                             : 0.f;
      bf z = __float2bfloat16_rn(float(scaled) + bias_value);
      pre[offset + c] = z;
      values[i] = apply_mask(float(z), mask, mask_row + c * ms.k);
      mx = fmaxf(mx, values[i]);
    }
    float sink = lane == 0 ? float(sinks[row_offset(b, h, q, ss)]) : -INFINITY;
    mx = fmaxf(mx, sink);
#pragma unroll
    for (int s = 16; s; s /= 2)
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, s));
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      values[i] = expf(values[i] - mx);
      sum = __fadd_rn(sum, values[i]);
    }
    float e = expf(sink - mx);
    sum = __fadd_rn(sum, e);
#pragma unroll
    for (int s = 16; s; s /= 2)
      sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, s));
    if (lane == 0) {
      stats[row * 3] = mx;
      stats[row * 3 + 1] = sum;
      stats[row * 3 + 2] = __fdiv_rn(e, sum);
    }
#pragma unroll
    for (int i = 0; i < 16; ++i)
      output[offset + i * 32 + lane] =
          __float2bfloat16_rn(__fdiv_rn(values[i], sum));
  } else {
    const float mx = stats[row * 3], sum = stats[row * 3 + 1];
    const int64_t grad_row = row_offset(b, h, q, ds);
    float dot = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      int c = i * 32 + lane;
      float z = apply_mask(float(pre[offset + c]), mask, mask_row + c * ms.k);
      values[i] = __fdiv_rn(expf(z - mx), sum);
      gradients[i] = __fmul_rn(values[i], float(dy[grad_row + c * ds.k]));
      dot = __fadd_rn(dot, gradients[i]);
    }
#pragma unroll
    for (int s = 16; s; s /= 2)
      dot = __fadd_rn(dot, __shfl_xor_sync(0xffffffffu, dot, s));
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      int c = i * 32 + lane;
      bf d = __float2bfloat16_rn(__fmaf_rn(-values[i], dot, gradients[i]));
      if constexpr (Reverse) {
        // Over a complete 512-key row, the low nine bits form a permutation.
        // One store per lane writes either its unique gradient or a padding
        // zero.
        const int64_t column = first - c;
        db[row_offset(b, h, q, bs) + (column & 511) * bs.k] =
            column >= 0 && column < 512 ? d : bf(0.f);
      } else {
        db[offset + c] = d;
      }
      output[offset + c] = __float2bfloat16_rn(float(d) * scale);
    }
    if (lane == 0)
      dk[row] = __float2bfloat16_rn(-stats[row * 3 + 2] * dot);
  }
}

template <bool Reverse>
int launch_sink_rows(const bf *scores, const bf *bias, const void *mask,
                     const bf *sinks, const bf *dy, bf *pre, float *stats,
                     bf *output, bf *db, bf *dk, int rows, int heads,
                     int queries, float scale, Strides bs, Strides ms,
                     Strides ss, Strides ds, int bf_mask, int backward,
                     const int64_t *distance, int64_t qstride,
                     cudaStream_t stream) {
  if (rows < 1 || heads < 1 || queries < 1 || (Reverse && !distance))
    return cudaErrorInvalidValue;
  const auto grid = (rows + 3) / 4;
#define RUN(M, B)                                                              \
  sink_rows<M, B, Reverse><<<grid, 128, 0, stream>>>(                          \
      scores, bias, static_cast<const M *>(mask), sinks, dy, pre, stats,       \
      output, db, dk, rows, heads, queries, scale, bs, ms, ss, ds, distance,   \
      qstride)
  if (backward) {
    if (bf_mask)
      RUN(bf, true);
    else
      RUN(float, true);
  } else {
    if (bf_mask)
      RUN(bf, false);
    else
      RUN(float, false);
  }
#undef RUN
  return cudaGetLastError();
}

extern "C" int
inkling_sink_rows(const bf *scores, const bf *bias, const void *mask,
                  const bf *sinks, const bf *dy, bf *pre, float *stats,
                  bf *output, bf *db, bf *dk, int rows, int heads, int queries,
                  float scale, Strides bs, Strides ms, Strides ss, Strides ds,
                  int bf_mask, int backward, cudaStream_t stream) {
  return launch_sink_rows<false>(
      scores, bias, mask, sinks, dy, pre, stats, output, db, dk, rows, heads,
      queries, scale, bs, ms, ss, ds, bf_mask, backward, nullptr, 0, stream);
}

extern "C" int inkling_relative_sink_rows(
    const bf *scores, const bf *bias, const void *mask, const bf *sinks,
    const bf *dy, bf *pre, float *stats, bf *output, bf *db, bf *dk, int rows,
    int heads, int queries, float scale, Strides bs, Strides ms, Strides ss,
    Strides ds, int bf_mask, int backward, const int64_t *distance,
    int64_t qstride, cudaStream_t stream) {
  return launch_sink_rows<true>(scores, bias, mask, sinks, dy, pre, stats,
                                output, db, dk, rows, heads, queries, scale, bs,
                                ms, ss, ds, bf_mask, backward, distance,
                                qstride, stream);
}

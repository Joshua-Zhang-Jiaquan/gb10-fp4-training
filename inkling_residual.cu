#include <cuda_bf16.h>
#include <cuda_runtime.h>

// One warp normalizes one state from the completed stack or current residual.
// Four interleaved lane sums reproduce the pinned FP32 ATen reduction.
template <class T, bool backward>
__device__ void normalize_state(const T *x, T *dx, const float *dy, float *y,
                                float *inv, int h, float eps,
                                float mean_factor) {
  const int lane = threadIdx.x % 32;
  float parts[4] = {};
  for (int k = lane * 4; k < h; k += 128) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float v = float(x[k + j]);
      const float rhs = backward ? dy[k + j] : v;
      parts[j] = __fadd_rn(parts[j], __fmul_rn(v, rhs));
    }
  }
  float sum =
      __fadd_rn(__fadd_rn(__fadd_rn(parts[0], parts[1]), parts[2]), parts[3]);
#pragma unroll
  for (int delta = 16; delta; delta /= 2)
    sum = __fadd_rn(sum, __shfl_down_sync(0xffffffffu, sum, delta));
  sum = __shfl_sync(0xffffffffu, sum, 0);
  float scale, correction = 0;
  if constexpr (backward) {
    scale = *inv;
    const float cube = __fmul_rn(__fmul_rn(scale, scale), scale);
    correction = __fmul_rn(__fmul_rn(__fmul_rn(-0.5f, sum), cube), 1.f / h);
  } else {
    scale = rsqrtf(__fadd_rn(__fmul_rn(sum, mean_factor), eps));
    if (!lane)
      *inv = scale;
  }
  for (int k = lane; k < h; k += 32) {
    const float v = float(x[k]);
    if constexpr (backward)
      dx[k] = T(__fadd_rn(__fmul_rn(dy[k], scale),
                          __fmul_rn(__fmul_rn(2.f, v), correction)));
    else
      y[k] = __fmul_rn(v, scale);
  }
}

// Inkling's full-width rows fit in registers across a 128-thread CTA. Each
// thread handles one of the four original partial sums of an ATen warp lane.
template <class T, bool backward, class Gradient>
__device__ void block_state(const T *x, T *dx, Gradient dy, float *y,
                            float *inv, float eps, float factor,
                            float *scratch) {
  constexpr int h = 2304, count = h / 128;
  const int t = threadIdx.x;
  float values[count], gradients[count], sum = 0;
#pragma unroll
  for (int i = 0; i < count; ++i) {
    values[i] = float(x[t + i * 128]);
    float rhs = values[i];
    if constexpr (backward)
      rhs = gradients[i] = dy[t + i * 128];
    sum = __fadd_rn(sum, __fmul_rn(values[i], rhs));
  }
  const float s1 = __shfl_down_sync(0xffffffffu, sum, 1);
  const float s2 = __shfl_down_sync(0xffffffffu, sum, 2);
  const float s3 = __shfl_down_sync(0xffffffffu, sum, 3);
  if (t % 4 == 0)
    scratch[t / 4] = __fadd_rn(__fadd_rn(__fadd_rn(sum, s1), s2), s3);
  __syncthreads();
  if (t < 32) {
    float total = scratch[t];
#pragma unroll
    for (int offset = 16; offset; offset /= 2)
      total = __fadd_rn(total, __shfl_down_sync(0xffffffffu, total, offset));
    if (!t) {
      if constexpr (backward) {
        const float scale = *inv;
        const float cube = __fmul_rn(__fmul_rn(scale, scale), scale);
        scratch[0] = scale;
        scratch[1] =
            __fmul_rn(__fmul_rn(__fmul_rn(-0.5f, total), cube), 1.f / h);
      } else {
        *inv = scratch[0] = rsqrtf(__fadd_rn(__fmul_rn(total, factor), eps));
      }
    }
  }
  __syncthreads();
  const float scale = scratch[0];
#pragma unroll
  for (int i = 0; i < count; ++i) {
    if constexpr (backward) {
      dx[t + i * 128] =
          T(__fadd_rn(__fmul_rn(gradients[i], scale),
                      __fmul_rn(__fmul_rn(2.f, values[i]), scratch[1])));
    } else
      y[t + i * 128] = __fmul_rn(values[i], scale);
  }
}

template <class T, bool backward, bool cooperative>
__device__ void state(const T *x, T *dx, const float *dy, float *y, float *inv,
                      int h, float eps, float factor, float *scratch) {
  if constexpr (cooperative)
    block_state<T, backward>(x, dx, dy, y, inv, eps, factor, scratch);
  else
    normalize_state<T, backward>(x, dx, dy, y, inv, h, eps, factor);
}

template <class B, class P, bool backward, bool cooperative>
__global__ void joined(const B *blocks, const P *partial, B *db, P *dp,
                       const float *dy, float *y, float *inv, int rows,
                       int states, int h, float eps, float factor) {
  __shared__ float scratch[32];
  const int row = cooperative ? blockIdx.x : blockIdx.x * 4 + threadIdx.x / 32;
  if (row >= rows)
    return;
  const int token = row / (states + 1), slot = row % (states + 1);
  const size_t out = size_t(row) * h;
  const float *upstream = backward ? dy + out : nullptr;
  float *output = backward ? nullptr : y + out;
  if (slot == states) {
    const size_t start = size_t(token) * h;
    state<P, backward, cooperative>(partial + start,
                                    backward ? dp + start : nullptr, upstream,
                                    output, inv + row, h, eps, factor, scratch);
  } else {
    const size_t start = (size_t(token) * states + slot) * h;
    state<B, backward, cooperative>(blocks + start,
                                    backward ? db + start : nullptr, upstream,
                                    output, inv + row, h, eps, factor, scratch);
  }
}

template <class B, class P, bool cooperative>
static void launch(const void *b, const void *p, void *db, void *dp,
                   const float *dy, float *y, float *inv, int rows, int states,
                   int h, float eps, cudaStream_t stream) {
  const float factor = float(rows) / float(size_t(rows) * h);
  const int blocks = cooperative ? rows : (rows + 3) / 4;
  const B *completed = static_cast<const B *>(b);
  const P *partial = static_cast<const P *>(p);
  if (dy)
    joined<B, P, true, cooperative><<<blocks, 128, 0, stream>>>(
        completed, partial, static_cast<B *>(db), static_cast<P *>(dp), dy,
        nullptr, inv, rows, states, h, eps, factor);
  else
    joined<B, P, false, cooperative><<<blocks, 128, 0, stream>>>(
        completed, partial, nullptr, nullptr, nullptr, y, inv, rows, states, h,
        eps, factor);
}

template <bool cooperative>
static int dispatch(const void *b, const void *p, void *db, void *dp,
                    const float *dy, float *y, float *inv, int rows, int states,
                    int h, float eps, int bf_b, int bf_p, cudaStream_t stream) {
  if (rows < 16 || states < 0 || h <= 0 || h > 4096 || h % 128)
    return cudaErrorInvalidValue;
  using bf = __nv_bfloat16;
  const auto fn = bf_b ? (bf_p ? launch<bf, bf, cooperative>
                               : launch<bf, float, cooperative>)
                       : (bf_p ? launch<float, bf, cooperative>
                               : launch<float, float, cooperative>);
  fn(b, p, db, dp, dy, y, inv, rows, states, h, eps, stream);
  return cudaGetLastError();
}

extern "C" int inkling_joined_rms(const void *b, const void *p, void *db,
                                  void *dp, const float *dy, float *y,
                                  float *inv, int rows, int states, int h,
                                  float eps, int bf_b, int bf_p,
                                  cudaStream_t stream) {
  return dispatch<false>(b, p, db, dp, dy, y, inv, rows, states, h, eps, bf_b,
                         bf_p, stream);
}

extern "C" int inkling_joined_rms_block(const void *b, const void *p, void *db,
                                        void *dp, const float *dy, float *y,
                                        float *inv, int rows, int states, int h,
                                        float eps, int bf_b, int bf_p,
                                        cudaStream_t stream) {
  const auto fn = h == 2304 ? dispatch<true> : dispatch<false>;
  return fn(b, p, db, dp, dy, y, inv, rows, states, h, eps, bf_b, bf_p, stream);
}

template <int Q> struct StateGradient {
  const float *dy, *query;
  float prob[Q], ds[Q];

  __device__ float operator[](int col) const {
    float value = 0, key = 0;
#pragma unroll
    for (int q = 0; q < Q; ++q) {
      value = __fmaf_rn(dy[q * 2304 + col], prob[q], value);
      key = __fmaf_rn(query[q * 2304 + col], ds[q], key);
    }
    return __fadd_rn(value, key);
  }
};

template <int Q, class T>
__device__ void write_mix_gradient(const void *input, void *output,
                                   size_t offset, StateGradient<Q> grad,
                                   float *inv, float *scratch) {
  block_state<T, true>(static_cast<const T *>(input) + offset,
                       static_cast<T *>(output) + offset, grad, nullptr, inv,
                       0.f, 0.f, scratch);
}

template <int Q>
__global__ void mix_norm_dx(const void *b, const void *p, void *db, void *dp,
                            const float *dy, const float *query,
                            const float *prob, const float *ds, float *inv,
                            int states, bool bf_b, bool bf_p) {
  __shared__ float scratch[32];
  const int row = blockIdx.x, token = row / (states + 1),
            slot = row % (states + 1);
  StateGradient<Q> grad;
  grad.dy = dy + size_t(token) * Q * 2304;
  grad.query = query;
#pragma unroll
  for (int i = 0; i < Q; ++i) {
    const int index = (token * Q + i) * (states + 1) + slot;
    grad.prob[i] = prob[index];
    grad.ds[i] = ds[index];
  }
  const bool partial = slot == states;
  const void *input = partial ? p : b;
  void *output = partial ? dp : db;
  const size_t offset =
      (partial ? size_t(token) : size_t(token) * states + slot) * 2304;
  if (partial ? bf_p : bf_b)
    write_mix_gradient<Q, __nv_bfloat16>(input, output, offset, grad, inv + row,
                                         scratch);
  else
    write_mix_gradient<Q, float>(input, output, offset, grad, inv + row,
                                 scratch);
}

extern "C" int inkling_mix_norm_dx(const void *b, const void *p, void *db,
                                   void *dp, const float *dy,
                                   const float *query, const float *prob,
                                   const float *ds, float *inv, int rows,
                                   int states, int queries, int bf_b, int bf_p,
                                   cudaStream_t stream) {
  if (rows < 16 || states < 0 || queries < 1 || queries > 4)
    return cudaErrorInvalidValue;
  auto fn = queries == 1   ? mix_norm_dx<1>
            : queries == 2 ? mix_norm_dx<2>
            : queries == 3 ? mix_norm_dx<3>
                           : mix_norm_dx<4>;
  fn<<<rows, 128, 0, stream>>>(b, p, db, dp, dy, query, prob, ds, inv, states,
                               bf_b, bf_p);
  return cudaGetLastError();
}

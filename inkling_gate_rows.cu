#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

struct GateStrides {
  int64_t batch, token, channel;
};

__device__ inline float sum_parts(const float (&parts)[4]) {
  float sum =
      __fadd_rn(__fadd_rn(__fadd_rn(parts[0], parts[1]), parts[2]), parts[3]);
  for (int delta = 16; delta; delta /= 2)
    sum = __fadd_rn(sum, __shfl_down_sync(0xffffffffu, sum, delta));
  return __shfl_sync(0xffffffffu, sum, 0);
}

// A warp owns one token's hidden or message vector. The reduction order
// matches ATen after the square or multiply creates a contiguous tensor.
template <class T, bool Backward>
__global__ void gate_rows(const float *h, const float *m, float *hi, float *mi,
                          T *joined, const float *f, const float *g,
                          const float *dy, float *dh, float *dm, int rows,
                          int tokens, int width, GateStrides hs, GateStrides ms,
                          GateStrides dys, float eps, float factor) {
  int row = blockIdx.x * 4 + threadIdx.x / 32;
  if (row >= rows)
    return;
  int lane = threadIdx.x % 32, branch = blockIdx.y;
  const auto stride = branch ? ms : hs;
  int b = row / tokens, t = row % tokens;
  const float *x = (branch ? m : h) + b * stride.batch + t * stride.token;
  T *state = joined + (int64_t(row) * 2 + branch) * width;
  float parts[4] = {};
  for (int c = lane * 4; c < width; c += 128) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float value = x[(c + j) * stride.channel];
      float rhs = Backward ? float(state[c + j]) : value;
      parts[j] = __fadd_rn(parts[j], __fmul_rn(value, rhs));
    }
  }
  float total = sum_parts(parts);
  float *inv = (branch ? mi : hi) + row;
  float scale, correction = 0.f;
  if constexpr (Backward) {
    scale = *inv;
    float cube = __fmul_rn(__fmul_rn(scale, scale), scale);
    correction = __fmul_rn(__fmul_rn(__fmul_rn(-0.5f, total), cube), factor);
  } else {
    scale = rsqrtf(__fadd_rn(__fmul_rn(total, factor), eps));
    if (!lane)
      *inv = scale;
  }
  for (int c = lane; c < width; c += 32) {
    float v = x[c * stride.channel];
    if constexpr (Backward) {
      int64_t idx = int64_t(row) * width + c;
      float gate = tanhf((branch ? g : f)[idx]);
      float direct_mix =
          __fmul_rn(dy[b * dys.batch + t * dys.token + c * dys.channel],
                    branch ? gate : __fsub_rn(1.f, gate));
      float direct_norm = __fmul_rn(float(state[c]), scale);
      (branch ? dm : dh)[idx] =
          __fadd_rn(__fadd_rn(direct_mix, direct_norm),
                    __fmul_rn(__fmul_rn(2.f, v), correction));
    } else {
      state[c] = T(__fmul_rn(v, scale));
    }
  }
}

template <class T>
static void launch(const float *h, const float *m, float *hi, float *mi,
                   void *states, const float *f, const float *g,
                   const float *dy, float *dh, float *dm, int rows, int tokens,
                   int width, GateStrides hs, GateStrides ms, GateStrides dys,
                   float eps, cudaStream_t stream) {
  const dim3 grid((rows + 3) / 4, 2);
  const float factor = float(rows) / float(size_t(rows) * width);
  if (dy)
    gate_rows<T, true><<<grid, 128, 0, stream>>>(
        h, m, hi, mi, static_cast<T *>(states), f, g, dy, dh, dm, rows, tokens,
        width, hs, ms, dys, eps, 1.f / width);
  else
    gate_rows<T, false><<<grid, 128, 0, stream>>>(
        h, m, hi, mi, static_cast<T *>(states), f, g, dy, dh, dm, rows, tokens,
        width, hs, ms, dys, eps, factor);
}

extern "C" int inkling_gate_rows(const float *h, const float *m, float *hi,
                                 float *mi, void *states, const float *f,
                                 const float *g, const float *dy, float *dh,
                                 float *dm, int rows, int tokens, int width,
                                 GateStrides hs, GateStrides ms,
                                 GateStrides dys, float eps, int bf16,
                                 cudaStream_t stream) {
  if (!h || !m || !hi || !mi || !states || (dy && (!f || !g || !dh || !dm)) ||
      rows < 16 || tokens <= 0 || rows % tokens || width < 128 ||
      width > 4096 || width % 128)
    return cudaErrorInvalidValue;
  if (bf16)
    launch<__nv_bfloat16>(h, m, hi, mi, states, f, g, dy, dh, dm, rows, tokens,
                          width, hs, ms, dys, eps, stream);
  else
    launch<float>(h, m, hi, mi, states, f, g, dy, dh, dm, rows, tokens, width,
                  hs, ms, dys, eps, stream);
  return cudaGetLastError();
}

// x.square() in the reference produces contiguous rows even when x is a
// batch-strided view. Match the ensuing reduction without writing the square.
__global__ void gate_inverse_rows(const float *x, float *out, int rows,
                                  int tokens, int width, int64_t sb, int64_t st,
                                  int64_t sc, float eps, float factor) {
  int row = blockIdx.x * 4 + threadIdx.x / 32;
  if (row >= rows)
    return;
  int lane = threadIdx.x % 32;
  x += (row / tokens) * sb + (row % tokens) * st;
  float parts[4] = {};
  for (int c = lane * 4; c < width; c += 128) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float v = x[(c + j) * sc];
      parts[j] = __fadd_rn(parts[j], __fmul_rn(v, v));
    }
  }
  float total = sum_parts(parts);
  if (!lane)
    out[row] = rsqrtf(__fadd_rn(__fmul_rn(total, factor), eps));
}

extern "C" int inkling_gate_inverse(const float *x, float *out, int rows,
                                    int tokens, int width, int64_t sb,
                                    int64_t st, int64_t sc, float eps,
                                    cudaStream_t stream) {
  if (!x || !out || tokens < 1 || rows < 16 || rows % tokens || width % 128 ||
      width < 128 || width > 4096)
    return cudaErrorInvalidValue;
  float factor = float(rows) / float(size_t(rows) * width);
  gate_inverse_rows<<<(rows + 3) / 4, 128, 0, stream>>>(
      x, out, rows, tokens, width, sb, st, sc, eps, factor);
  return cudaGetLastError();
}

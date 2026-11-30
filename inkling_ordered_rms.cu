#include <cuda_bf16.h>
#include <cuda_runtime.h>

__device__ __forceinline__ float warp_sum4(const float (&parts)[4]) {
    float total = __fadd_rn(__fadd_rn(__fadd_rn(parts[0], parts[1]), parts[2]), parts[3]);
    #pragma unroll
    for (int delta = 16; delta; delta /= 2)
        total = __fadd_rn(total, __shfl_down_sync(0xffffffffu, total, delta));
    total = __shfl_sync(0xffffffffu, total, 0);
    return total;
}

// Match the pinned ATen FP32 innermost contiguous reduction for >=16 rows
// and widths divisible by 128, up to 4096. A lane visits four interleaved
// columns per iteration. A warp then reduces its lane sums in descending order.
template <class T, class W, bool backward, class D = T, bool split = false>
__global__ void ordered_rms(const T* x, const W* weight, const D* dy,
                            float* inverse, T* out, int rows, int h,
                            float eps, float mean_factor, float* d_inverse = nullptr) {
    const int row = blockIdx.x * 4 + threadIdx.x / 32;
    if (row >= rows) return;
    const int lane = threadIdx.x % 32;
    const size_t start = size_t(row) * h;
    float parts[4] = {};
    for (int k = lane * 4; k < h; k += 128) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float val = float(x[start + k + j]);
            float term;
            if constexpr (backward) {
                float d = float(dy[start + k + j]);
                if (weight) d = __fmul_rn(d, float(weight[k + j]));
                term = __fmul_rn(val, d);
            } else {
                term = __fmul_rn(val, val);
            }
            parts[j] = __fadd_rn(parts[j], term);
        }
    }
    float total = warp_sum4(parts);
    float scale, correction = 0;
    if constexpr (backward) {
        scale = inverse[row];
        if constexpr (split) {
            if (lane == 0) d_inverse[row] = total;
        } else {
            const float cube = __fmul_rn(__fmul_rn(scale, scale), scale);
            correction = __fmul_rn(__fmul_rn(__fmul_rn(-0.5f, total), cube), 1.f / h);
        }
    } else {
        scale = rsqrtf(__fadd_rn(__fmul_rn(total, mean_factor), eps));
        if (lane == 0) inverse[row] = scale;
        if (!out) return;
    }
    for (int k = lane; k < h; k += 32) {
        const float val = float(x[start + k]);
        float result;
        if constexpr (backward) {
            float d = float(dy[start + k]);
            if (weight) d = __fmul_rn(d, float(weight[k]));
            result = __fmul_rn(d, scale);
            if constexpr (!split)
                result = __fadd_rn(result, __fmul_rn(__fmul_rn(2.f, val), correction));
        } else {
            result = __fmul_rn(val, scale);
            if (weight) result = __fmul_rn(result, float(weight[k]));
        }
        out[start + k] = T(result);
    }
}

template <class T, class W>
static void launch_rms(const T* x, const W* weight, const T* dy, float* inv, T* out,
                       int rows, int h, float eps, cudaStream_t stream) {
    const int blocks = (rows + 3) / 4;
    const float factor = float(rows) / float(size_t(rows) * h);
    if (dy) ordered_rms<T, W, true><<<blocks, 128, 0, stream>>>(x, weight, dy, inv, out, rows, h, eps, factor);
    else ordered_rms<T, W, false><<<blocks, 128, 0, stream>>>(x, weight, dy, inv, out, rows, h, eps, factor);
}

template <class T>
static void dispatch_rms(const void* x, const void* weight, const void* dy, float* inv,
                         void* out, int rows, int h, float eps, bool bf_weight, cudaStream_t stream) {
    if (bf_weight)
        launch_rms(static_cast<const T*>(x), static_cast<const __nv_bfloat16*>(weight),
                   static_cast<const T*>(dy), inv, static_cast<T*>(out), rows, h, eps, stream);
    else
        launch_rms(static_cast<const T*>(x), static_cast<const float*>(weight),
                   static_cast<const T*>(dy), inv, static_cast<T*>(out), rows, h, eps, stream);
}

extern "C" int inkling_ordered_rms(const void* x, const void* w, const void* dy, float* inv,
                                   void* out, int rows, int h, float eps, int bf_x, int bf_w, cudaStream_t stream) {
    if (rows < 16 || h <= 0 || h > 4096 || h % 128) return cudaErrorInvalidValue;
    if (bf_x) dispatch_rms<__nv_bfloat16>(x, w, dy, inv, out, rows, h, eps, bf_w, stream);
    else dispatch_rms<float>(x, w, dy, inv, out, rows, h, eps, bf_w, stream);
    return cudaGetLastError();
}

template <class D, class W>
static void launch_apply_dx(const float* x, const void* w, const void* dy, float* inv,
                            float* dx, float* d_inv, int rows, int h, cudaStream_t stream) {
    ordered_rms<float, W, true, D, true><<<(rows + 3) / 4, 128, 0, stream>>>(
        x, static_cast<const W*>(w), static_cast<const D*>(dy), inv, dx, rows, h, 0.f, 0.f, d_inv);
}

extern "C" int inkling_ordered_apply_dx(const float* x, const void* w, const void* dy, float* inv,
                                        float* dx, float* d_inv, int rows, int h,
                                        int bf_dy, int bf_w, cudaStream_t stream) {
    if (rows < 16 || h <= 0 || h > 4096 || h % 128) return cudaErrorInvalidValue;
    using bf = __nv_bfloat16;
    const auto launch = bf_dy ? (bf_w ? launch_apply_dx<bf, bf> : launch_apply_dx<bf, float>)
                              : (bf_w ? launch_apply_dx<float, bf> : launch_apply_dx<float, float>);
    launch(x, w, dy, inv, dx, d_inv, rows, h, stream);
    return cudaGetLastError();
}

// Reduce the derivative of each inverse RMS while writing the direct
// activation gradient. Keep the inverse and activation as separate edges.
template <typename D>
__global__ void gate_apply_dx(const float* hidden, const float* message, const D* dy,
                             const float* hi, const float* mi, float* dh, float* dm,
                             float* dhi, float* dmi, int rows, int tokens, int width,
                             int64_t hb, int64_t ht, int64_t hc,
                             int64_t mb, int64_t mt, int64_t mc) {
    const int row = blockIdx.x * 4 + threadIdx.x / 32;
    if (row >= rows) return;
    const bool msg = blockIdx.y != 0;
    const int lane = threadIdx.x % 32;
    const int64_t src = (row / tokens) * (msg ? mb : hb) + (row % tokens) * (msg ? mt : ht);
    const float* x = (msg ? message : hidden) + src;
    const int64_t stride = msg ? mc : hc;
    const float inv = (msg ? mi : hi)[row];
    float* dx = (msg ? dm : dh) + int64_t(row) * width;
    dy += (2 * int64_t(row) + int(msg)) * width;
    float parts[4] = {};
    for (int c = lane * 4; c < width; c += 128) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float grad = float(dy[c+j]);
            parts[j] = __fadd_rn(parts[j], __fmul_rn(grad, x[(c+j)*stride]));
            dx[c+j] = __fmul_rn(grad, inv);
        }
    }
    const float result = warp_sum4(parts);
    if (lane == 0) (msg ? dmi : dhi)[row] = result;
}

extern "C" int inkling_gate_apply_dx(const float* h, const float* m, const void* dy,
    const float* hi, const float* mi, float* dh, float* dm, float* dhi, float* dmi,
    int rows, int tokens, int width, int bf16,
    int64_t hb, int64_t ht, int64_t hc, int64_t mb, int64_t mt, int64_t mc,
    cudaStream_t stream) {
    if (tokens <= 0 || rows < 16 || rows % tokens || width <= 0 || width > 4096 || width % 128)
        return cudaErrorInvalidValue;
    dim3 grid((rows + 3)/4, 2);
    if (bf16) gate_apply_dx<<<grid,128,0,stream>>>(h,m,static_cast<const __nv_bfloat16*>(dy),
        hi,mi,dh,dm,dhi,dmi,rows,tokens,width,hb,ht,hc,mb,mt,mc);
    else gate_apply_dx<<<grid,128,0,stream>>>(h,m,static_cast<const float*>(dy),
        hi,mi,dh,dm,dhi,dmi,rows,tokens,width,hb,ht,hc,mb,mt,mc);
    return cudaGetLastError();
}

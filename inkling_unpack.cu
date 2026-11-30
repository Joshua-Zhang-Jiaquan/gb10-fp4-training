#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <cuda_runtime.h>
#include <stdint.h>

// A thread expands two adjacent E2M1 values. Scale order matches the original
// float32 decoder, including its positive zero for both zero encodings.
__device__ __constant__ float inkling_levels[16] = {
    0, .5f, 1, 1.5f, 2, 3, 4, 6, 0, -.5f, -1, -1.5f, -2, -3, -4, -6};

// Adjacent threads own adjacent input columns. Each reads 16 input rows,
// reproduces the BF16 cast in the reference, and encodes one transposed block.
__global__ void transpose_master_blocks(const uint8_t* codes, const uint8_t* scales,
                                        const float* outer, uint8_t* tc, uint8_t* ts,
                                        int rows, int cols) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= cols) return;
    const int row = blockIdx.y * 16;
    const size_t offset = (size_t(blockIdx.z) * rows + row) * cols;
    const float g = outer[blockIdx.z];
    float values[16], vmax = 0.f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        size_t index = offset + size_t(i) * cols + col;
        const uint8_t packed = codes[index / 2];
        const uint8_t id = (col & 1) ? packed >> 4 : packed & 15;
        __nv_fp8_e4m3 scale;
        scale.__x = scales[index / 16];
        const float value = __fmul_rn(__fmul_rn(inkling_levels[id], float(scale)), g);
        values[i] = float(__float2bfloat16_rn(value));
        vmax = fmaxf(vmax, fabsf(values[i]));
    }
    const size_t dest = (size_t(blockIdx.z) * cols + col) * (rows / 16) + blockIdx.y;
    const float gain = fmaxf(g, 1.e-30f);
    __nv_fp8_e4m3 scale(fminf(448.f, vmax / (6.f * gain)));
    ts[dest] = scale.__x;
    const float inv = scale.__x ? 1.f / (float(scale) * gain) : 0.f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float2 pair = make_float2(values[2*i] * inv, values[2*i+1] * inv);
        tc[dest*8+i] = __nv_cvt_float2_to_fp4x2(pair, __NV_E2M1, cudaRoundNearest);
    }
}

extern "C" int inkling_transpose_master(const uint8_t* codes, const uint8_t* scales,
                                        const float* outer, uint8_t* tc, uint8_t* ts,
                                        int experts, int rows, int cols, cudaStream_t stream) {
    if (experts <= 0 || experts > 65535 || rows <= 0 || rows % 64 || rows / 16 > 65535 ||
        cols <= 0 || cols % 16) return cudaErrorInvalidValue;
    transpose_master_blocks<<<dim3((cols+127)/128, rows/16, experts), 128, 0, stream>>>(
        codes, scales, outer, tc, ts, rows, cols);
    return cudaGetLastError();
}

template <typename T>
__global__ void inkling_unpack_pairs(const uint8_t* codes, const uint8_t* scales,
                                     const float* outer, T* output,
                                     size_t bytes, size_t bytes_per_expert) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= bytes) return;
    __nv_fp8_e4m3 scale;
    scale.__x = scales[i / 8];
    const float block = float(scale);
    const float g = outer[i / bytes_per_expert];
    const uint8_t pair = codes[i];
    output[2 * i] = T(__fmul_rn(__fmul_rn(inkling_levels[pair & 15], block), g));
    output[2 * i + 1] = T(__fmul_rn(__fmul_rn(inkling_levels[pair >> 4], block), g));
}

extern "C" int inkling_unpack(const uint8_t* codes, const uint8_t* scales,
                              const float* outer, void* out, size_t bytes,
                              size_t bytes_per_expert, int bf16, cudaStream_t stream) {
    if (!bytes || !bytes_per_expert || bytes % bytes_per_expert || bytes_per_expert % 8)
        return cudaErrorInvalidValue;
    const unsigned int blocks = (bytes + 255) / 256;
    if (bf16)
        inkling_unpack_pairs<<<blocks, 256, 0, stream>>>(codes, scales, outer,
            static_cast<__nv_bfloat16*>(out), bytes, bytes_per_expert);
    else
        inkling_unpack_pairs<<<blocks, 256, 0, stream>>>(codes, scales, outer,
            static_cast<float*>(out), bytes, bytes_per_expert);
    return cudaGetLastError();
}

// The GEMM already rounded its result to BF16. Apply the token's FP32
// scale after that rounding to preserve the original product exactly.
__global__ void inkling_scale_rows(__nv_bfloat16* product, const float* gains, int cols) {
    const size_t row = blockIdx.y + size_t(gridDim.y) * blockIdx.z;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col < cols) {
        const size_t index = row * cols + col;
        product[index] = __float2bfloat16_rn(__fmul_rn(__bfloat162float(product[index]), gains[row]));
    }
}

extern "C" int inkling_row_scale(__nv_bfloat16* product, const float* gains,
                                 int groups, int rows, int cols, cudaStream_t stream) {
    if (groups <= 0 || groups > 65535 || rows <= 0 || rows > 65535 || cols <= 0)
        return cudaErrorInvalidValue;
    inkling_scale_rows<<<dim3((cols + 255) / 256, rows, groups), 256, 0, stream>>>(
        product, gains, cols);
    return cudaGetLastError();
}

template<bool Backward>
__global__ void capped_swiglu(const __nv_bfloat16* x, const __nv_bfloat16* dy,
                              __nv_bfloat16* out, size_t size, int width,
                              float gate_cap, float up_cap) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size) return;
    size_t first = i + (i / width) * width;
    float gate = float(x[first]), up = float(x[first + width]);
    float tg = tanhf(gate / gate_cap), tu = tanhf(up / up_cap);
    float g = tg * gate_cap, u = tu * up_cap;
    float s = 1.0f / (1.0f + expf(-gate));
    if constexpr (Backward) {
        float d = float(dy[i]), du = (g * s) * d, dz = d * u;
        float dg = (dz * s * gate_cap) * (1.0f - tg * tg) / gate_cap;
        float ds = (dz * g) * (1.0f - s) * s;
        out[first] = __float2bfloat16_rn(dg + ds);
        out[first + width] = __float2bfloat16_rn((du * up_cap) * (1.0f - tu * tu) / up_cap);
    } else {
        out[i] = __float2bfloat16_rn((g * s) * u);
    }
}

extern "C" int inkling_capped_swiglu(const __nv_bfloat16* x, const __nv_bfloat16* dy,
                                     __nv_bfloat16* out, size_t size, int width,
                                     float gate_cap, float up_cap, cudaStream_t stream) {
    if (width <= 0 || size % width || gate_cap <= 0 || up_cap <= 0) return cudaErrorInvalidValue;
    if (!size) return cudaSuccess;
    if (dy) capped_swiglu<true><<<(size+255)/256,256,0,stream>>>(x,dy,out,size,width,gate_cap,up_cap);
    else capped_swiglu<false><<<(size+255)/256,256,0,stream>>>(x,dy,out,size,width,gate_cap,up_cap);
    return cudaGetLastError();
}

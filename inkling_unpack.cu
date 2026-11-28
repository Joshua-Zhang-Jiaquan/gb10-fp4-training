#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>

// A thread expands two adjacent E2M1 values. Scale order matches the original
// float32 decoder, including its positive zero for both zero encodings.
__device__ __constant__ float inkling_levels[16] = {
    0, .5f, 1, 1.5f, 2, 3, 4, 6, 0, -.5f, -1, -1.5f, -2, -3, -4, -6};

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

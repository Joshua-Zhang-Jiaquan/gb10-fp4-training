#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

// Row-major packed E2M1 and contiguous UE4M3 scales, both along K.
// A warp computes 16 x 8 outputs. Grid Z selects a routed expert.
__global__ void grouped_nvfp4(const uint32_t* a, const uint32_t* b,
                              const uint32_t* sa, const uint32_t* sb,
                              const float* ga, const float* gb,
                              __nv_bfloat16* out, int m, int n, int k) {
    int lane = threadIdx.x % 32;
    int quad = lane / 4, slot = lane % 4;
    int row = blockIdx.y * 16 + quad;
    int col = (blockIdx.x * 4 + threadIdx.x / 32) * 8 + quad;
    if (col - quad >= n) return;
    int e = blockIdx.z;
    a += (size_t)e*m*(k/8);
    b += (size_t)e*n*(k/8);
    sa += (size_t)e*m*(k/64);
    sb += (size_t)e*n*(k/64);
    float acc[4] = {};
    for (int t = 0; t < k/64; ++t) {
        int ar = row*(k/8) + t*8 + slot;
        int br = col*(k/8) + t*8 + slot;
        uint32_t a0 = row < m ? a[ar] : 0;
        uint32_t a1 = row+8 < m ? a[ar+8*(k/8)] : 0;
        uint32_t a2 = row < m ? a[ar+4] : 0;
        uint32_t a3 = row+8 < m ? a[ar+8*(k/8)+4] : 0;
        uint32_t b0 = b[br], b1 = b[br+4];
        int sr = row + (slot & 1)*8;
        uint32_t as = sr < m ? sa[sr*(k/64)+t] : 0;
        uint32_t bs = sb[col*(k/64)+t];
        asm volatile(
            "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};"
            : "+f"(acc[0]),"+f"(acc[1]),"+f"(acc[2]),"+f"(acc[3])
            : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1),"r"(as),"r"(bs));
    }
    int oc = col - quad + 2*slot;
    float scale = ga[e]*gb[e];
    out += (size_t)e*m*n;
    #pragma unroll
    for (int i=0;i<4;i++) {
        int r = row + (i/2)*8;
        if (r < m) out[r*n + oc + i%2] = __float2bfloat16(acc[i]*scale);
    }
}

// Reuse an A fragment across four adjacent N fragments. Each warp owns 16x32.
template<bool Indexed>
__global__ void grouped_nvfp4_wide(const uint32_t* a, const uint32_t* b,
                                   const uint32_t* sa, const uint32_t* sb,
                                   const float* ga,const float* gb,
                                   __nv_bfloat16* out,int m,int n,int k,
                                   const int64_t* expert_ids=nullptr,int expert_count=0) {
    const int lane=threadIdx.x%32, quad=lane/4, slot=lane%4;
    const int row=blockIdx.y*16 + quad;
    const int first_col=(blockIdx.x*4+threadIdx.x/32)*32;
    if (first_col>=n) return;
    const int e=blockIdx.z;
    const int64_t expert=Indexed ? expert_ids[e] : e;
    if (Indexed && (expert<0 || expert>=expert_count)) return;
    a+=(size_t)e*m*(k/8); b+=(size_t)expert*n*(k/8);
    sa+=(size_t)e*m*(k/64); sb+=(size_t)expert*n*(k/64);
    out+=(size_t)e*m*n;
    float acc[4][4]={};
    for (int t=0;t<k/64;t++) {
        int ar=row*(k/8)+t*8+slot;
        uint32_t a0=row<m?a[ar]:0, a2=row<m?a[ar+4]:0;
        uint32_t a1=row+8<m?a[ar+8*(k/8)]:0, a3=row+8<m?a[ar+8*(k/8)+4]:0;
        int sr=row+8*(slot&1);
        uint32_t as=sr<m?sa[sr*(k/64)+t]:0;
        #pragma unroll
        for(int f=0;f<4;f++) {
            int col=first_col+8*f+quad;
            int br=col*(k/8)+t*8+slot;
            uint32_t bs=sb[col*(k/64)+t];
            asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
                "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};"
                : "+f"(acc[f][0]),"+f"(acc[f][1]),"+f"(acc[f][2]),"+f"(acc[f][3])
                : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b[br]),"r"(b[br+4]),"r"(as),"r"(bs));
        }
    }
    float g=ga[e]*gb[expert];
    #pragma unroll
    for(int f=0;f<4;f++) {
        #pragma unroll
        for(int i=0;i<4;i++) {
            int r=row+8*(i/2), col=first_col+8*f+slot*2+i%2;
            if(r<m) out[r*n+col]=__float2bfloat16(acc[f][i]*g);
        }
    }
}

extern "C" int launch_indexed(const void* a,const void* b,const void* sa,const void* sb,
                              const void* ga,const void* gb,const void* ids,void* out,
                              int assignments,int experts,int n,int k,cudaStream_t stream) {
    if (assignments<1 || assignments>65535 || experts<1 || n<32 || n%32 || k<64 || k%64)
        return cudaErrorInvalidValue;
    grouped_nvfp4_wide<true><<<dim3((n+127)/128,1,assignments),128,0,stream>>>(
        (const uint32_t*)a,(const uint32_t*)b,(const uint32_t*)sa,(const uint32_t*)sb,
        (const float*)ga,(const float*)gb,(__nv_bfloat16*)out,1,n,k,(const int64_t*)ids,experts);
    return cudaGetLastError();
}

extern "C" int launch(const void* a,const void* b,const void* sa,const void* sb,
                      const void* ga,const void* gb,void* out,int e,int m,int n,int k,
                      cudaStream_t stream) {
    if (e<=0 || e>65535 || m<0 || n<=0 || n%8 || k<=0 || k%64) return cudaErrorInvalidValue;
    if (!m) return cudaSuccess;
    if (n%32==0) {
        grouped_nvfp4_wide<false><<<dim3((n+127)/128,(m+15)/16,e),128,0,stream>>>(
            (const uint32_t*)a,(const uint32_t*)b,(const uint32_t*)sa,(const uint32_t*)sb,
            (const float*)ga,(const float*)gb,(__nv_bfloat16*)out,m,n,k);
        return cudaGetLastError();
    }
    grouped_nvfp4<<<dim3((n+31)/32,(m+15)/16,e),128,0,stream>>>(
        (const uint32_t*)a,(const uint32_t*)b,(const uint32_t*)sa,(const uint32_t*)sb,
        (const float*)ga,(const float*)gb,(__nv_bfloat16*)out,m,n,k);
    return cudaGetLastError();
}
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <math_constants.h>

// One thread owns one complete 16-value NVFP4 block and its scale.
__global__ void pack16(const __nv_bfloat16* x, uint8_t* q, uint8_t* scales,
                       const float* global, int blocks_per_expert, int blocks) {
    int block = blockIdx.x * blockDim.x + threadIdx.x;
    if (block >= blocks) return;
    x += (size_t)block*16;
    float vmax = 0;
    #pragma unroll
    for (int j=0; j<16; ++j) vmax = fmaxf(vmax, fabsf(__bfloat162float(x[j])));
    float g = global[block / blocks_per_expert];
    __nv_fp8_e4m3 s(fminf(448.f, vmax/(6.f*g)));
    scales[block] = s.__x;
    float inv = s.__x ? 1.f/(float(s)*g) : 0.f;
    #pragma unroll
    for (int j=0; j<8; ++j) {
        float2 pair = make_float2(float(x[2*j])*inv, float(x[2*j+1])*inv);
        q[(size_t)block*8+j] = __nv_cvt_float2_to_fp4x2(pair, __NV_E2M1, cudaRoundNearest);
    }
}

extern "C" int pack(const void* x,void* q,void* scales,const void* g,
                    int e,int blocks_per_expert,cudaStream_t stream) {
    int count=e*blocks_per_expert;
    if (!count) return cudaSuccess;
    pack16<<<(count+127)/128,128,0,stream>>>((const __nv_bfloat16*)x,(uint8_t*)q,
        (uint8_t*)scales,(const float*)g,blocks_per_expert,count);
    return cudaGetLastError();
}

// One CTA per token makes the outer scale independent of the batch, expert
// load and future positions. Each worker selects the lower-MAE E4M3 block
// scale produced by mapping the maximum of its 16 values to four or six.
template<int routes>
__global__ void pack_token_46(const __nv_bfloat16* x, uint8_t* payload,
                             uint8_t* scales, float* outer, int cols, const int64_t* restore) {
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
        if (tid < stride) maxima[tid] = fmaxf(maxima[tid], maxima[tid + stride]);
        __syncthreads();
    }
    const float g = fmaxf(maxima[0], 1.e-20f) / 2688.f;
    size_t dest[routes];
    #pragma unroll
    for (int route = 0; route < routes; ++route) {
        if constexpr (routes == 1) dest[route] = row;
        else dest[route] = restore[size_t(row) * routes + route];
        if (tid == 0 && dest[route] < size_t(gridDim.x) * routes) outer[dest[route]] = g;
    }
    for (int block = tid; block < cols / 16; block += threads) {
        float values[16], amax = 0.f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            values[j] = float(x[16*block + j]);
            amax = fmaxf(amax, fabsf(values[j]));
        }
        uint8_t best_codes[8], best_scale = 0;
        float best_error = CUDART_INF_F;
        #pragma unroll
        for (int choice = 0; choice < 2; ++choice) {
            __nv_fp8_e4m3 s(fminf(448.f, amax / ((choice ? 4.f : 6.f) * g)));
            const float effective = float(s)*g;
            const float inv = effective > 0.f ? 1.f/effective : 0.f;
            uint8_t codes[8];
            float error = 0.f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float2 pair = make_float2(values[2*j]*inv, values[2*j+1]*inv);
                codes[j] = __nv_cvt_float2_to_fp4x2(pair, __NV_E2M1, cudaRoundNearest);
                __half2 decoded = __nv_cvt_fp4x2_to_halfraw2(codes[j], __NV_E2M1);
                float2 v = __half22float2(decoded);
                error += fabsf(v.x*effective-values[2*j]) + fabsf(v.y*effective-values[2*j+1]);
            }
            if (error < best_error) {
                best_error = error;
                best_scale = s.__x;
                #pragma unroll
                for (int j = 0; j < 8; ++j) best_codes[j] = codes[j];
            }
        }
        #pragma unroll
        for (int route = 0; route < routes; ++route) {
            if constexpr (routes > 1)
                if (dest[route] >= size_t(gridDim.x) * routes) continue;
            const size_t pos = dest[route] * (cols/16) + block;
            scales[pos] = best_scale;
            #pragma unroll
            for (int j = 0; j < 8; ++j) payload[8*pos+j] = best_codes[j];
        }
    }
}

extern "C" int pack_tokens(const void* x, void* q, void* s, void* g,
                           int rows, int cols, cudaStream_t stream) {
    if (rows <= 0 || cols <= 0 || cols % 16) return cudaErrorInvalidValue;
    pack_token_46<1><<<rows, 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x), static_cast<uint8_t*>(q),
        static_cast<uint8_t*>(s), static_cast<float*>(g), cols, nullptr);
    return cudaGetLastError();
}

extern "C" int pack_routed_tokens(const void* x, void* q, void* s, void* g,
                                  const int64_t* restore, int rows, int cols,
                                  cudaStream_t stream) {
    if (!restore || rows <= 0 || cols <= 0 || cols % 16) return cudaErrorInvalidValue;
    pack_token_46<8><<<rows, 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x), static_cast<uint8_t*>(q),
        static_cast<uint8_t*>(s), static_cast<float*>(g), cols, restore);
    return cudaGetLastError();
}

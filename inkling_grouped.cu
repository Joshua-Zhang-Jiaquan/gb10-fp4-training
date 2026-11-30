// Device-scheduled, variable-M FP4 expert products with BF16 output on SM121.
#include "inkling_pack.cuh"
#include "cute/tensor.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/group_array_problem_shape.hpp"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/util/packed_stride.hpp"

namespace inkling_grouped {
using namespace cute;
using F4 = cutlass::nv_float4_t<cutlass::float_e2m1_t>;
using B16 = cutlass::bfloat16_t;
using Arch = cutlass::arch::Sm120;
using Op = cutlass::arch::OpClassBlockScaledTensorOp;
using Tile = Shape<_128,_128,_128>;
#if defined(INKLING_GROUPED_PINGPONG)
using Schedule = cutlass::gemm::KernelPtrArrayTmaWarpSpecializedPingpong;
#else
using Schedule = cutlass::gemm::collective::KernelScheduleAuto;
#endif
using Cluster = Shape<_1,_1,_1>;
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
#if defined(INKLING_GROUPED_ROW_GAIN)
namespace fusion = cutlass::epilogue::fusion;
constexpr auto round_bf16 = cutlass::FloatRoundStyle::round_to_nearest;
// Preserve both BF16 conversions of the separate GEMM and row-scale kernels.
using ExpertProduct = fusion::Sm90EVT<
    fusion::Sm90Compute<cutlass::multiplies, B16, float, round_bf16>,
    fusion::Sm90ScalarBroadcastPtrArray<float, Stride<_0,_0,int64_t>>,
    fusion::Sm90AccFetch>;
using RowGain = fusion::Sm90ColBroadcast<0, Tile, float*, float, Stride<_1,_0,_0>, 1>;
using ScaledProduct = fusion::Sm90EVT<
    fusion::Sm90Compute<cutlass::multiplies, B16, float, round_bf16>, RowGain, ExpertProduct>;
#endif
using Epilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
    Arch, Op, Tile, Cluster, cutlass::epilogue::collective::EpilogueTileAuto,
    float, float, B16, Row*, 8, B16, Row*, 8,
    cutlass::epilogue::collective::EpilogueScheduleAuto
#if defined(INKLING_GROUPED_ROW_GAIN)
    , ScaledProduct
#endif
    >::CollectiveOp;
using Mainloop = typename cutlass::gemm::collective::CollectiveBuilder<
    Arch, Op, F4, Row*, 32, F4, Col*, 32, float, Tile, Cluster,
    cutlass::gemm::collective::StageCountAutoCarveout<sizeof(typename Epilogue::SharedStorage)>,
    Schedule>::CollectiveOp;
using Problems = cutlass::gemm::GroupProblemShape<Shape<int,int,int>>;
using Kernel = cutlass::gemm::kernel::GemmUniversal<Problems,Mainloop,Epilogue>;
using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
using Scale = F4::ScaleFactorType;
using Config = Mainloop::Sm1xxBlkScaledConfig;
constexpr int max_groups = 128;

struct Descriptors {
    Problems::UnderlyingProblemShape shapes[max_groups];
    F4::DataType const *a[max_groups], *b[max_groups];
    B16 const *c[max_groups];
    B16 *d[max_groups];
    Scale const *sa[max_groups], *sb[max_groups];
    float const *alpha[max_groups];
#if defined(INKLING_GROUPED_ROW_GAIN)
    float const *row_gain[max_groups];
#endif
    Kernel::InternalStrideA da[max_groups];
    Kernel::InternalStrideB db[max_groups];
    Kernel::InternalStrideC dc[max_groups];
    Kernel::InternalStrideD dd[max_groups];
    Mainloop::InternalLayoutSFA la[max_groups];
    Mainloop::InternalLayoutSFB lb[max_groups];
};

__device__ size_t aligned_start(int const* ends, int group) {
    // At most 127 extra rows per preceding group. Give each group an
    // independent 128-row-aligned interval without a second prefix scan.
    int start = group ? ends[group - 1] : 0;
    return (size_t(start) / 128 + group) * 128;
}

struct GroupedTokenScale {
    const int* ends;
    int groups;
    int n;

    __device__ size_t operator()(size_t row, int block, int k) const {
        // Upper bound skips empty experts, including leading and trailing empty bins.
        int lo = 0, hi = groups;
        while (lo < hi) {
            const int mid = (lo + hi) / 2;
            if (row < size_t(ends[mid])) hi = mid;
            else lo = mid + 1;
        }
        const int start = lo ? ends[lo - 1] : 0;
        auto layout = Config::tile_atom_to_shape_SFA(make_shape(ends[lo] - start, n, k, 1));
        return aligned_start(ends, lo) * (k / 16) + layout(int(row) - start, block * 16, 0);
    }
};

__global__ void describe(Descriptors* meta, const int* ends, const uint8_t* aq,
                         const uint8_t* bq, const uint8_t* swa, const uint8_t* swb,
                         const float* gains, const float* row_gain, B16* out, int groups, int n, int k) {
    int e = threadIdx.x;
    if (e >= groups) return;
    int start = e ? ends[e-1] : 0;
    int m = ends[e] - start;
    auto shape = make_shape(m,n,k,1);
    meta->shapes[e] = make_shape(m,n,k);
    meta->a[e] = reinterpret_cast<F4::DataType const*>(aq + size_t(start)*k/2);
    meta->b[e] = reinterpret_cast<F4::DataType const*>(bq + size_t(e)*n*k/2);
    meta->sa[e] = reinterpret_cast<Scale const*>(swa + aligned_start(ends,e)*(k/16));
    meta->sb[e] = reinterpret_cast<Scale const*>(swb + size_t(e)*((n+127)/128*128)*(k/16));
    meta->alpha[e] = gains + e;
#if defined(INKLING_GROUPED_ROW_GAIN)
    meta->row_gain[e] = row_gain + start;
#endif
    meta->d[e] = out + size_t(start)*n;
    meta->c[e] = meta->d[e];
    meta->da[e] = cutlass::make_cute_packed_stride(Kernel::InternalStrideA{}, {m,k,1});
    meta->db[e] = cutlass::make_cute_packed_stride(Kernel::InternalStrideB{}, {n,k,1});
    meta->dc[e] = cutlass::make_cute_packed_stride(Kernel::InternalStrideC{}, {m,n,1});
    meta->dd[e] = cutlass::make_cute_packed_stride(Kernel::InternalStrideD{}, {m,n,1});
    meta->la[e] = Config::tile_atom_to_shape_SFA(shape);
    meta->lb[e] = Config::tile_atom_to_shape_SFB(shape);
}

__global__ void arrange_inputs(const int* ends, const uint8_t* src, uint8_t* dest, int n, int k) {
    int e = blockIdx.y, start = e ? ends[e-1] : 0, m = ends[e]-start;
    auto layout = Config::tile_atom_to_shape_SFA(make_shape(m,n,k,1));
    dest += aligned_start(ends,e)*(k/16);
    src += size_t(start)*(k/16);
    for (int i=blockIdx.x*blockDim.x+threadIdx.x; i<m*(k/16); i+=gridDim.x*blockDim.x)
        dest[layout(i/(k/16),(i%(k/16))*16,0)] = src[i];
}

__global__ void arrange_weights(const uint8_t* src, uint8_t* dest, int n, int k) {
    int e = blockIdx.y;
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n*(k/16)) return;
    auto layout = Config::tile_atom_to_shape_SFB(make_shape(1,n,k,1));
    dest += size_t(e)*((n+127)/128*128)*(k/16);
    dest[layout(i/(k/16),(i%(k/16))*16,0)] = src[size_t(e)*n*(k/16)+i];
}
} // namespace inkling_grouped

using namespace inkling_grouped;

extern "C" size_t grouped_metadata_bytes() { return sizeof(Descriptors); }

extern "C" int grouped_pack_tokens(const __nv_bfloat16* x, uint8_t* q, uint8_t* s,
                                   float* outer, const int* ends, int groups, int rows,
                                   int n, int k, cudaStream_t stream) {
    if (!ends || groups < 1 || groups > max_groups || rows <= 0 || n <= 0 || k <= 0 || k % 64)
        return cudaErrorInvalidValue;
    pack_token_46<1><<<rows, 128, 0, stream>>>(x, q, s, outer, k, nullptr,
                                               GroupedTokenScale{ends, groups, n});
    return cudaGetLastError();
}

extern "C" int grouped_arrange_scales(const int* ends, const uint8_t* src, uint8_t* dst,
                                      int groups, int n, int k, cudaStream_t stream) {
    if (!ends || !src || !dst || groups < 1 || groups > max_groups || n <= 0 || k <= 0 || k % 64)
        return cudaErrorInvalidValue;
    arrange_inputs<<<dim3(64, groups), 256, 0, stream>>>(ends, src, dst, n, k);
    return cudaGetLastError();
}

extern "C" int grouped_weight_scales(const uint8_t* src, uint8_t* dest,
                                     int e, int n, int k, cudaStream_t stream) {
    arrange_weights<<<dim3((n*(k/16)+255)/256,e),256,0,stream>>>(src,dest,n,k);
    return cudaGetLastError();
}

#if defined(INKLING_GROUPED_ROW_GAIN)
extern "C" int grouped_product_row_gain(const float* row_gain,
#else
extern "C" int grouped_product(
#endif
                               const uint8_t* aq, const uint8_t* bq, const uint8_t* sa,
                               const uint8_t* swb, const float* gains, const int* ends,
                               uint8_t* swa, B16* output, void* descriptors, void* workspace,
                               size_t workspace_bytes, int e, int rows, int n, int k,
                               int device, int sms, cudaStream_t stream) {
    if (e<1 || e>max_groups || rows<=0 || n%8 || k%64) return -1;
#if defined(INKLING_GROUPED_ROW_GAIN)
    if (!row_gain) return -1;
#else
    const float* row_gain = nullptr;
#endif
    auto* meta = static_cast<Descriptors*>(descriptors);
    describe<<<1,max_groups,0,stream>>>(meta,ends,aq,bq,swa,swb,gains,row_gain,output,e,n,k);
    if (sa) arrange_inputs<<<dim3(64,e),256,0,stream>>>(ends,sa,swa,n,k);
    cutlass::KernelHardwareInfo hw{};
    hw.device_id=device;
    hw.sm_count=sms;
    typename Gemm::Arguments args{
        cutlass::gemm::GemmUniversalMode::kGrouped,{e,meta->shapes,nullptr},
        {meta->a,meta->da,meta->b,meta->db,meta->sa,meta->la,meta->sb,meta->lb},
        {{},meta->c,meta->dc,meta->d,meta->dd},hw};
#if defined(INKLING_GROUPED_ROW_GAIN)
    args.epilogue.thread = {
        {meta->row_gain, 1.f, {}},
        {{{1.f}, {nullptr}, {meta->alpha}, {Stride<_0,_0,int64_t>{_0{},_0{},1}}}, {}, {}},
        {}};
#else
    args.epilogue.thread.alpha_ptr_array=meta->alpha;
    args.epilogue.thread.dAlpha={_0{},_0{},1};
#endif
    Gemm op;
    if (op.get_workspace_size(args)>workspace_bytes) return -2;
    auto rc=op.can_implement(args);
    if (rc==cutlass::Status::kSuccess) rc=op.initialize(args,workspace,stream);
    if (rc==cutlass::Status::kSuccess) rc=op.run(stream);
    return int(rc);
}

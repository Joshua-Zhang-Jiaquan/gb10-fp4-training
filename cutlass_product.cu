// CUTLASS collective configuration follows NVIDIA's example 79a.
#include "cute/tensor.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/util/packed_stride.hpp"

using namespace cute;
using FP4 = cutlass::nv_float4_t<cutlass::float_e2m1_t>;
using BF16 = cutlass::bfloat16_t;
using Arch = cutlass::arch::Sm120;
using Op = cutlass::arch::OpClassBlockScaledTensorOp;
using BlockTile = Shape<_128,_128,_128>;
using Cluster = Shape<_1,_1,_1>;
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
using Epilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
    Arch,Op,BlockTile,Cluster,cutlass::epilogue::collective::EpilogueTileAuto,
    float,float,BF16,Row,8,BF16,Row,8,cutlass::epilogue::collective::EpilogueScheduleAuto>::CollectiveOp;
using Mainloop = typename cutlass::gemm::collective::CollectiveBuilder<
    Arch,Op,FP4,Row,32,FP4,Col,32,float,BlockTile,Cluster,
    cutlass::gemm::collective::StageCountAutoCarveout<sizeof(typename Epilogue::SharedStorage)>,
    cutlass::gemm::KernelTmaWarpSpecializedPingpong>::CollectiveOp;
using Kernel = cutlass::gemm::kernel::GemmUniversal<Shape<int,int,int,int>,Mainloop,Epilogue>;
using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
using Scale = FP4::ScaleFactorType;

template<class Layout>
__global__ void reorder(const uint8_t* src,uint8_t* dest,Layout layout,int rows,int k,int count) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<count) {
        int rg=i/(k/16);
        dest[layout(rg%rows,(i%(k/16))*16,rg/rows)]=src[i];
    }
}

extern "C" int cutlass_product(const void* a,const void* b,const uint8_t* sa,const uint8_t* sb,
                               uint8_t* sw_a,uint8_t* sw_b,const float* gains,void* out,
                               void* workspace,size_t space,int e,int m,int n,int k,cudaStream_t stream) {
    auto shape=make_shape(m,n,k,e);
    using ScaleConfig=Mainloop::Sm1xxBlkScaledConfig;
    auto la=ScaleConfig::tile_atom_to_shape_SFA(shape);
    auto lb=ScaleConfig::tile_atom_to_shape_SFB(shape);
    auto da=cutlass::make_cute_packed_stride(Kernel::StrideA{},{m,k,e});
    auto db=cutlass::make_cute_packed_stride(Kernel::StrideB{},{n,k,e});
    auto dd=cutlass::make_cute_packed_stride(Kernel::StrideD{},{m,n,e});
    Gemm::Arguments args{cutlass::gemm::GemmUniversalMode::kGemm,shape,
        {(const FP4::DataType*)a,da,(const FP4::DataType*)b,db,(const Scale*)sw_a,la,(const Scale*)sw_b,lb},
        {{1.f,0.f},(const BF16*)out,dd,(BF16*)out,dd}};
    args.epilogue.thread.alpha_ptr=gains;
    args.epilogue.thread.dAlpha={_0{},_0{},1};
    Gemm op;
    if(op.can_implement(args)!=cutlass::Status::kSuccess) return -1;
    if(op.get_workspace_size(args)>space) return -2;
    reorder<<<(e*m*(k/16)+255)/256,256,0,stream>>>(sa,sw_a,la,m,k,e*m*(k/16));
    if (sb != nullptr) {
        reorder<<<(e*n*(k/16)+255)/256,256,0,stream>>>(sb,sw_b,lb,n,k,e*n*(k/16));
    }
    auto status=op.initialize(args,workspace,stream);
    if(status!=cutlass::Status::kSuccess)return int(status);
    return int(op.run(stream));
}

// A distinct entry point lets Python safely detect older shared libraries.
extern "C" int cutlass_product_prepared(const void* a, const void* b, const uint8_t* sa,
        const uint8_t*, uint8_t* sw_a, uint8_t* sw_b, const float* gains, void* out,
        void* workspace, size_t space, int e, int m, int n, int k, cudaStream_t stream) {
    return cutlass_product(a, b, sa, nullptr, sw_a, sw_b, gains, out, workspace,
                           space, e, m, n, k, stream);
}

#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
: "${CUTLASS_DIR:?Set CUTLASS_DIR to the CUTLASS v4.3.5 checkout}"
mkdir -p build
cuda_root="${CUDA_HOME:-/usr/local/cuda}"
driver_lib="$cuda_root/lib64/stubs"
if [[ -f /usr/lib/wsl/lib/libcuda.so ]]; then
    driver_lib=/usr/lib/wsl/lib
fi
build_kernel() {
    local source=$1 output=$2
    shift 2
    "$cuda_root/bin/nvcc" "$@" -std=c++17 -O3 -gencode arch=compute_121a,code=sm_121a \
    --expt-relaxed-constexpr --expt-extended-lambda --shared -Xcompiler=-fPIC \
    -I"$CUTLASS_DIR/include" -I"$CUTLASS_DIR/tools/util/include" "$source" \
    -L"$driver_lib" -lcuda -o "$output"
}
build_kernel cutlass_product.cu build/libcutlass_fp4.so
build_kernel inkling_grouped.cu build/libinkling_grouped.so

if [[ ${INKLING_BUILD_GROUPED_VARIANTS:-0} == 1 ]]; then
    build_kernel inkling_grouped.cu build/libinkling_grouped-row-gain.so -DINKLING_GROUPED_ROW_GAIN
    build_kernel inkling_grouped.cu build/libinkling_grouped-pingpong.so -DINKLING_GROUPED_PINGPONG
fi

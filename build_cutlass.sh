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
"${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" -std=c++17 -O3 -gencode arch=compute_121a,code=sm_121a \
    --expt-relaxed-constexpr --expt-extended-lambda --shared -Xcompiler=-fPIC \
    -I"$CUTLASS_DIR/include" -I"$CUTLASS_DIR/tools/util/include" cutlass_product.cu \
    -L"$driver_lib" -lcuda -o build/libcutlass_fp4.so

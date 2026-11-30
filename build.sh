#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
mkdir -p build
"${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" -gencode arch=compute_121a,code=sm_121a -O3 --shared -Xcompiler=-fPIC native.cu -o build/libnvfp4.so
"${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" -gencode arch=compute_121a,code=sm_121a -O3 --shared -Xcompiler=-fPIC inkling_unpack.cu -o build/libinkling_unpack.so
"${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" -gencode arch=compute_121a,code=sm_121a -O3 --shared -Xcompiler=-fPIC inkling_ordered_rms.cu -o build/libinkling_ordered_rms.so
"${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" -gencode arch=compute_121a,code=sm_121a -O3 --shared -Xcompiler=-fPIC inkling_residual.cu -o build/libinkling_residual.so
"${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" -gencode arch=compute_121a,code=sm_121a -O3 --shared -Xcompiler=-fPIC inkling_route_grad.cu -o build/libinkling_route_grad.so
"${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" -gencode arch=compute_121a,code=sm_121a -O3 --shared -Xcompiler=-fPIC inkling_wgrad.cu -o build/libinkling_wgrad.so
"${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" -gencode arch=compute_121a,code=sm_121a -O3 --shared -Xcompiler=-fPIC inkling_sink_rows.cu -o build/libinkling_sink_rows.so
"${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" -gencode arch=compute_121a,code=sm_121a -O3 --shared -Xcompiler=-fPIC inkling_head_clip.cu -o build/libinkling_head_clip.so
"${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" -gencode arch=compute_121a,code=sm_121a -O3 --shared -Xcompiler=-fPIC inkling_gate_rows.cu -o build/libinkling_gate_rows.so
"${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" -gencode arch=compute_121a,code=sm_121a -O3 --shared -Xcompiler=-fPIC inkling_token_block.cu -o build/libinkling_token_block.so

# Kernel and infrastructure audit on RTX Spark N1X

The [fivefold training audit](FIVEFOLD.md) compares the expert input gradient, attention gates, decoder casts, head dispatch and dense weight-scale caching. It includes independent full-update repeats, the remaining bottlenecks and same-checkpoint inference.

The [allocation-fill experiment](ALLOCATION-FILLS.md) reports the preceding trainer’s full-update throughput, launch counts and remaining costs.

The [four-tap convolution audit](SHORT-CONVOLUTION.md) includes the current 16-update trainer, a stride-only correctness experiment, CUDA Graph launch counts and the measured remaining bottlenecks.

The [grouped projection audit](GROUPED-GAIN.md) measures the fused NVFP4 epilogue, activation packing and standalone inference on the same weights.

The [message-gate experiments](MESSAGE-GATES.md) report full-update speed, shared-gradient behavior and a matched run under a 68 GiB allocation limit.

The [sliding-attention follow-up](SLIDING-ATTENTION.md) measures fused relative bias, causal and dense matrix products, graph capture and the storage held by autograd.

The [head-clipping and training infrastructure follow-up](HEAD-CLIPPING.md) reached 216.26 predicted tokens/s over 16 updates and measured direct FP4 scale packing, ordered message-gate gradients and CUDA Graph training.

The [expert gradient and attention follow-up](EXPERT-GRADIENTS.md) measures ordered adapter gradients, strided gates, compact sliding attention and overlapped checkpoint writes. The combined training replay reached 200.82–201.41 predicted tokens/s over five updates and 204.61 in a separate 16-update run.

The [expert routing, vocabulary loss and I/O follow-up](EXPERT-TRAFFIC.md) measures the current training bottlenecks, two native grouped schedules, warmed and cold-hinted checkpoint loading, and exact replay.

The [residual mixer and infrastructure follow-up](RESIDUAL-MIXER.md) compares full-update throughput, attention-gradient arithmetic, memory pressure, trained-checkpoint inference, and cold and warm mapped reloads.

The [expert adapter and attention follow-up](ADAPTER-KERNELS.md) includes a repeated full-model replay, exact and approximate rank-16 kernels, a full CUDA Graph, checkpoint tradeoffs, per-operator backward costs and standalone inference.

The [routing and normalization measurements](ROUTING.md) cover the top-eight reduction, expert LoRA padding and output, residual-only checkpointing, normalization gradient order and standalone inference.

The [full-step and initialization measurements](ELEMENTWISE.md) cover activation packing and scaling, capped SwiGLU gradients, compact LoRA storage, residual checkpointing and the native transposed-master kernel. The [backward kernel audit](BACKWARD.md) covers relative-position and convolution gradients.

The [follow-up experiments on active expert rows](ACTIVE-ROWS.md) include an integrated SM121a grouped training kernel, BF16 adapter forward and backward, matched development results and a full-update profile.

The production baseline is commit `187768e` on SM121. Native E2M1 instructions are present in both projection directions. The biggest opportunity in the Inkling path is the number of expert rows submitted to those instructions. In the original 512-position route capture, the padded-to-active ratio ranged from 3.16 to 16.00 over 48 logical layer calls. Even a fast GEMM spends time on the padding. [Real route distributions](full/expert-activation.json) · [Disassembly](native-instructions.txt)

## Where the work goes

| Code path | What the implementation does | Next optimization or measurement |
| --- | --- | --- |
| Expert training and prefill | `InklingExperts.forward` stably sorts token assignments, reads the largest bin on the CPU and allocates that capacity for every expert. Both base projections and the two low-rank products per adapter see the rectangular shape. | Gather active rows for SwiGLU now. Move the two projections to a device-scheduled grouped GEMM using per-expert lengths. Preserve stable assignment order, FP32 routing-weight reduction and its gradient. |
| CUTLASS base GEMMs | The repository launches a 128×128×128 tile with one pingpong schedule. It allocates both swizzled scale buffers and a 1 MiB workspace and reorders both operands’ scale bytes every call. The hybrid dispatcher selects by expert count, N and M. | Keep an immutable swizzled weight-scale view per physical master and direction, invalidated at merge, reload or device migration. Measure cache bytes, hit rate and warm/cold latency. Sweep tile and schedule with the actual M,N,K histogram. Give concurrent streams separate scratch storage. |
| Small projections and indexed decode | The warp path reuses an A fragment over four N fragments. Indexed decode selects the expert on device and bypasses sorting for up to four tokens. Its output still goes through scale application, activation and route reduction. | Preserve indexed decode for small batches. Time wider batches separately. Fuse operations only if BF16 rounding points, sampled logits and full request latency agree. |
| Activation packing and products | The token packer reads the BF16 row to find its maximum, then evaluates two FP4 codebooks per 16 values. `TokenProduct` performs another FP32 scale multiplication after the GEMM has rounded to BF16. | Measure quantization separately from GEMM. Vector loads, warp reductions and merging scale application into the epilogue are candidates. Changing the scale estimator changes the model numerics and needs quality evaluation. |
| Controls, embedding and loop | Controls are unpacked on access. Embeddings gather code and scale rows before unpacking. Physical layers 6–17 are invoked three times. The static causal convolution has a PyTorch fallback, and the model also has a separate dynamic-weight convolution. | Count repeated decodes of the same physical control per forward. Bound any temporary decoded cache by its lifetime and bytes. Compare the width-four static convolution with the upstream CUDA implementation, including its incremental state. [Dao-AILab causal-conv1d](https://github.com/Dao-AILab/causal-conv1d) |
| Vocabulary head and loss | The official model converts head output to float and applies its logit softcap. The trainer materializes all vocabulary logits for cross-entropy. At 2,048 positions × 200,058 entries, one FP32 tensor is 1.53 GiB. | Prototype sequence-chunked or fused head/loss, preserving softcap, vocabulary slicing and the quantized input-gradient rule. Check per-token losses and gradients before measuring peak memory and update time. [Apple Cut Cross-Entropy](https://github.com/apple/ml-cross-entropy) |
| Transpose, merge and storage | Backward builds a derived packed transpose in tiles. Merge refits scales and recomputes tiles for rounding. Checkpoint groups are transferred to host and serialized individually under an atomic directory rename. | Keep canonical masters packed. Compare bounded double-buffered transfers and serialization, measure write bandwidth and host RSS, and verify an interrupted save plus fresh reload. Compare load performance on the same filesystem before attributing gains to serialization. |

The 64-position training profile contains 193 CUTLASS wrapper calls (860.7 ms) and 572 warp calls (170.4 ms). A 64-position prefill plus one cached token contains 98 CUTLASS calls (420.9 ms), 576 warp calls (161.0 ms) and 96 indexed calls (36.8 ms). Wrapper intervals include dispatch and scale layout work. Training casts/copies accounted for 1,267 ms of self operator stream time. These measurements overlap, and this WSL setup supplied no hardware kernel timestamps. They identify experiments to run but cannot establish tensor-core occupancy. [Training trace and operator times](full/profiles/train-profile.json) · [Inference trace and operator times](full/profiles/inference-profile.json)

## Related implementations and transfer limits

- NVIDIA's CUTLASS 79d is the closest implementation to the missing training path. The pinned v4.3.5 source supports SM121, uses a pointer-array grouped GEMM and includes cooperative and pingpong schedules. Its sample uses an FP4 output epilogue. Inkling requires BF16 output and a separate per-token gain for both forward and input-gradient products. [Pinned CUTLASS 79d source](https://github.com/NVIDIA/cutlass/blob/v4.3.5/examples/79_blackwell_geforce_gemm/79d_blackwell_geforce_nvfp4_grouped_gemm.cu)
- MegaBlocks demonstrates dropless training with block-sparse expert computation. Megatron Core describes device-side dynamic expert sizes and separating graph-safe work from dynamic regions. Here, `int(counts.max())` introduces a host synchronization inside each padded expert call. Moving counts and tile scheduling onto the GPU is a prerequisite for capturing this path in a CUDA graph. [MegaBlocks, MLSys](https://proceedings.mlsys.org/paper_files/paper/2023/hash/5a54f79333768effe7e8927bcccffe40-Abstract-mlsys2023.html) · [Megatron Core technical report](https://arxiv.org/html/2603.07685v2) · [PyTorch CUDA graph constraints](https://docs.pytorch.org/docs/stable/notes/cuda.html)
- NVIDIA Transformer Engine documents directional NVFP4 quantization and two-dimensional weight scaling. A transpose or recipe change here must preserve the released row-scaled master contract and be evaluated against the existing backward rule. A faster result on datacenter Blackwell cannot establish SM121 performance. [Transformer Engine NVFP4 recipe](https://docs.nvidia.com/deeplearning/transformer-engine/features/low_precision_training/nvfp4/nvfp4.html)
- The repository's earlier 2048³ microbenchmark reported 259.3 TFLOP/s for a prepacked GEMM and 159.4 through the wrapper. NVIDIA lists the DGX Spark 1 PFLOP figure for theoretical FP4 with hardware sparsity. The local N1X tests used dense per-expert weight matrices and a different machine. Routing selects experts whose individual weight matrices remain dense. [Repository microbenchmark](../../README.md) · [DGX Spark specifications](https://www.nvidia.com/en-us/products/workstations/dgx-spark/)

## Changes tested on the full model

The compact SwiGLU path was previously measured on three individual expert modules. The full-model A/B used fresh processes in padded, compact, compact, padded order, with the same starting masters, LoRA initialization and five training batches. For the first pair, throughput rose from 38.66 to 47.62 predicted tokens/s. For the second it rose from 37.87 to 48.72. Peak allocated GPU memory fell from 49.90 to 44.02 GiB. All five losses and the final parameter, optimizer and CUDA RNG digests matched in every run. Fresh training now selects this path; older runs recover their original policy from their load record. [Full training trials](kernel-audit/training.json)

The new CUDA row-scale kernel consumes the fresh BF16 GEMM output, multiplies it by the original per-token FP32 gain and rounds back to BF16 in place. This removes the temporary FP32 product tensors and preserves both rounding points. An actual 2304→3072 projection reproduced its forward output and input gradient exactly. Nine cached positions on the selected full model reproduced all 1,800,522 logits. At batch one with a 512-token prompt and 32 generated tokens, four alternating trials per implementation reduced median time to first token from 3.14 to 2.44 s, median request latency from 11.51 to 10.60 s, and increased decode from 3.70 to 3.80 tokens/s. [Paired requests and projection checks](kernel-audit/row-scale.json)

With compact activation enabled in both training processes, fused row scaling increased throughput from 48.61 to 63.03 predicted tokens/s and reduced peak allocation from 45.10 to 42.83 GiB. All five losses and the final adapter, optimizer and RNG digests matched. This last comparison ran fused first and control second. The new build uses fused row scaling by default and detects older binaries automatically. Re-evaluating the selected checkpoint with both changes reproduced every development document loss, the sampled logits and the eight prompt scores. The 15,360-token development loss remained 1.744101 nats/token. The short training replays establish update parity over five steps. [State digests and throughput](kernel-audit/training.json) · [Development parity, resume and Granite regressions](kernel-audit/verification.json)

Fresh profiles with both optimizations recorded 765 training projection calls and 770 inference projection calls. The native wrappers occupied 685 ms of a 6,683 ms instrumented training span and 390 ms of a 4,227 ms inference span. CUPTI still supplied no hardware kernel timestamps. The synchronized workload replays above provide the speed comparisons. [Updated training profile](kernel-audit/train-profile.json) · [Updated inference profile](kernel-audit/inference-profile.json)

Inference timing files now record the execution backend, effective settings and hashes of the prompt inputs, native implementations and libraries. Previously two implementations producing identical logits could reuse each other's timing files. A regression test simulates interruption after a backend change and checks that stale timings cannot reappear. [Benchmark resume regression](../../test_inkling_benchmark.py)

## The next infrastructure change

Implement variable-length grouped expert projections for training and prefill. The prototype compiled and ran NVIDIA's unmodified 79d example for SM121a. On the selected checkpoint's 512-token development prefill, the median-padding logical call was physical layer 11. Its 4,096 assignments touched 93 of 128 experts, and the busiest expert received 337 rows. The gate/up projection was 2304×2304. The sample’s 32-row alignment required 45,056 submitted rows with the common capacity and 5,888 with per-expert capacities. [Counts, shapes and timings](kernel-audit/grouped.json)

| CUTLASS schedule | Common capacity | Per-expert capacities | Speedup |
| --- | ---: | ---: | ---: |
| Cooperative | 2.855 ms | 1.458 ms | 1.96× |
| Pingpong | 2.573 ms | 1.568 ms | 1.64× |

Each entry is a median of four fresh runs, each timing 20 iterations including GEMM initialization. Both schedules passed the upstream small-case host reference. The full-size probe used generated tensors with the recorded shapes and the example's FP4 output. It establishes local hardware support and the effect of submitting fewer rows in this microbenchmark. The production BF16 epilogue, activation packing, route permutation, adapter operations and backward pass still need integration.

1. Carry the existing stable token order, per-expert counts and offsets on device. Allocate a bounded reusable buffer for descriptors and packed assignments. Compare restored token order and outputs at zero, singleton and hot experts.
2. Reuse physical weight payloads directly. Cache the weight-scale layout for each direction, then gather and pack activation rows into the corresponding scale layout. Keep the published BF16 rounding point and the following FP32 row gain.
3. Implement input gradients with the existing requantized transpose. Compute LoRA A/B and route-weight gradients on the same compact assignments. Compare against the padded path at real layer shapes and across all three passes.
4. Time the complete five-update replay and 512/2,048-token prefill at batch one and two. Count setup, packing, restoration and peak allocation. Keep the indexed small-batch decode path. If numerical order changes, rerun paired development loss and next-update resume before using the new backend for a training round.

## Reproduce

Use the pinned environment and kernel build from the [Inkling instructions](../../INKLING.md). Set `BASE` to the untrained packed model, `FINAL` to the selected packed model, `DATA` to the prepared corpus and `OUT` to a fresh directory. Training uses 5 updates per process, 2,048 predicted positions per update and microbatch four. Update 1 includes warmup and update 2 records a trace. The adapter, optimizer and RNG digests are computed after timing.

```bash
set -e
mkdir -p "$OUT"
export NVFP4_BACKEND=hybrid INKLING_FUSED_UNPACK=1 INKLING_CUDA_BUDGET_GIB=84
for trial in dense-1 compact-1 compact-2 dense-2 fused-row control-row; do
  case "$trial" in dense-*) compact=0;; *) compact=1;; esac
  case "$trial" in fused-row) fused=1;; *) fused=0;; esac
  INKLING_COMPACT_EXPERT_ACTIVATION=$compact INKLING_FUSED_ROW_SCALE=$fused \
    python inkling_train.py bench --model "$BASE" --data "$DATA" --out "$OUT/$trial" \
      --steps 5 --microbatch 4 --checkpointing --verify-bench-state
done
INKLING_COMPACT_EXPERT_ACTIVATION=0 python inkling_rowscale_bench.py \
  --model "$FINAL" --data "$DATA" --out "$OUT/row-scale.json"
nvcc -std=c++17 -O3 -gencode arch=compute_121a,code=sm_121a \
  --expt-relaxed-constexpr --expt-extended-lambda -I"$CUTLASS_DIR/include" \
  -I"$CUTLASS_DIR/tools/util/include" -I"$CUTLASS_DIR/examples/common" \
  "$CUTLASS_DIR/examples/79_blackwell_geforce_gemm/79d_blackwell_geforce_nvfp4_grouped_gemm.cu" \
  -L/usr/lib/wsl/lib -lcuda -o "$OUT/grouped-79d"
python inkling_grouped_probe.py --binary "$OUT/grouped-79d" \
  --route "$OUT/row-scale.json" --out "$OUT/grouped.json"
```

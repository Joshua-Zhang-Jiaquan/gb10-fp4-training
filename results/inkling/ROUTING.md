# Expert routing, LoRA and normalization on RTX Spark N1X

The full-width, fixed-three-pass Inkling replay reached **133.99 predicted tokens/s** with identical training and development results to a fresh **111.42 tokens/s** control. This is **2.13×** the original 63.03 baseline. The fivefold target is 315.15 tokens/s, or 6.50 seconds per 2,048-target update. The measured update takes 15.28 seconds on average. [Per-update times, memory, losses and hashes](kernel-audit/routing/training.json)

## Full-workload measurements

Each fresh process used the same starting packed masters, seed, 16-rank adapters with alpha 32, four 512-token sequences per update, and five training updates. Rates use the 6,144 predicted positions in updates 3–5 and synchronized wall time. The first two updates include initialization and tracing. Peak allocation includes all five. Measurements use one local N1X under ARM64 WSL, with an 84 GiB allocator budget.

| Configuration | Tokens/s | Peak allocated GiB | Development nats/token | Final training state matches control |
|---|---:|---:|---:|---|
| Fresh compact LoRA and eager routing control | 111.42 | 70.99 | 1.922669 | Yes |
| Ordered top-eight routing | 116.85 | 67.61 | 1.922669 | Yes |
| Also fuse tile padding and the LoRA output epilogue | 121.29 | 67.62 | 1.922669 | Yes |
| Also retain gate activations and checkpoint only residual mixers | 125.51 | 72.85 | 1.922669 | Yes |
| Also fuse inverse RMS while preserving both gradient paths | 130.92 | 72.85 | 1.922669 | Yes |
| Also trim empty LoRA tiles before the batched products | **133.99** | **72.84** | **1.922669** | **Yes** |
| Full ordered RMS fusion, with gate checkpointing | 128.56 | 67.58 | 1.923810 | No |

The 125.51 run reproduced all five losses, the adapter and optimizer hash, CUDA RNG hash, each of 30 development document losses, sampled logits, and all eight scored prompt records. The timed updates ranged from 16.25 to 16.40 seconds. Removing all regional checkpoints exceeded the budget during the second update, following one successful update. These development replays use the untrained packed starting checkpoint. The separate three-round experiment measured the quality of the trained, adapter-free checkpoint. [Five-update evidence](kernel-audit/routing/training.json) · [Three-round held-out results](RESULTS.md)

Preserving the direct activation and inverse-scale paths through autograd restored every one of those checks at **130.92 tokens/s**. The three timed updates took 15.61–15.68 s. The native operation computes a single inverse RMS per row and the backward pass returns the contribution from the variance branch. PyTorch applies the inverse and accumulates contributions at the shared input. This isolates the effect of changing the normalization boundary while retaining the same masters and training batches. [Training comparisons](kernel-audit/routing/training.json) · [Normalization implementation](../../inkling_rms.py) · [Memory-limit observation](kernel-audit/routing/no-checkpoint.json)

## Which kernels still dominate

On the compact control, an instrumented update spent **6.22 s** in the backbone forward, **0.23 s** in the vocabulary head and loss, **11.94 s** in backward and **0.06 s** in the optimizer. The forward contained **2.56 s** of expert work, **1.26 s** of sliding attention, **0.71 s** of message gates and **0.63 s** of block residual attention. These are inclusive CUDA-stream intervals. The grouped FP4 base wrappers occupied 1.19 s across both directions, including packing and scaling. Even eliminating their entire measured cost would leave most of the gap to the target. [Full-update stream intervals](kernel-audit/routing/update-components.json)

With ordered routing and the LoRA epilogue, the 96 tiled projection backward nodes occupied 1.89 s. Elementwise multiply backward occupied 1.79 s across 1,832 nodes, batched matrix multiply backward 1.57 s across 912 nodes, and power backward 0.75 s across 512 nodes. Ordered route-combine backward took 0.29 s across 48 nodes. Timings include work triggered by each original autograd node and instrumentation overhead. [Backward node timings](kernel-audit/routing/backward-epilogue.json)

The profiler now associates initial autograd nodes with the forward module that created them, using the pinned runtime's sequence numbers. On the residual-only checkpoint configuration with eager RMS, expert backward accounted for 3.00 s, sliding attention 1.92 s, block residual attention 1.69 s and message gates 0.92 s. Static four-tap convolution backward accounted for 0.18 s. In sliding attention, batched matrix multiply backward took 0.44 s, casts 0.26 s, softmax 0.21 s and slicing 0.14 s. This attribution assigns checkpoint replay to its triggering node and leaves work outside the measured modules visible. [Per-module and per-operator measurements](kernel-audit/routing/backward-residuals.json)

The final configuration's traced update recorded 587 CUTLASS SM121a calls, 192 grouped CUTLASS calls, and eight wide NVFP4 calls. Their wrapper intervals summed to **1.105 s**. Wrapper events describe submitted projection work and cannot establish Tensor Core occupancy. The complete five-update invocation, including initialization, one traced update and development evaluation, took **154.69 s** versus **178.93 s** for the fresh control. These are single invocation observations and do not predict an entire 128-update round. [Native call trace](kernel-audit/routing/native-trace.json) · [Wrapper statistics](kernel-audit/routing/native-summary.json) · [Process timings](kernel-audit/routing/wall-times.json)

With inverse RMS enabled and static tiles, expert backward still occupied **2.97 s**, sliding attention **1.85 s**, block residual attention **1.31 s**, and message gates **0.84 s**. Moving from the best measured 15.28 s/update to the 6.50 s target requires removing **8.78 s**. Neither an isolated FP4 GEMM replacement nor any one of these backward families accounts for that gap. [Updated module attribution](kernel-audit/routing/backward-edges.json)

## Implementations and numerical checks

- **Top-eight routing.** Read the sorted expert rows directly, multiply by FP32 router weights and reduce in the four-accumulator order used by the pinned ATen kernel. Explicit round-to-nearest FP32 instructions preserved the operation order on SM121a. Backward writes expert gradients to sorted positions and leaves the hidden-axis router gradient sum to ATen. Other top-k values use the original implementation. [Kernel](../../inkling_combine.py) · [Pinned ATen CUDA reduction](https://github.com/pytorch/pytorch/blob/70d99e998b4955e0049d13a98d77ae1b14db1f45/aten/src/ATen/native/cuda/Reduce.cuh)
- **Expert LoRA.** Build a device-side mapping from padded rows to active tokens once per routed layer call. The first kernel gathers active rows and writes zeros to unused lanes. The output kernel gathers the second cuBLAS product, scales and rounds it to BF16, then adds it to the base result. Backward fuses padding with gradient scaling. The two BF16 batched products and the FP32 tile weight-gradient reduction retain their original shapes. On trained round-one adapters, one prefill and eight cached positions reproduced all 1,800,522 logits. [Epilogue](../../inkling_tile_epilogue.py) · [Fixed-weight comparison](kernel-audit/routing/routing-parity.json)
- **Normalization.** The ordered CUDA kernel follows the pinned contiguous FP32 reduction for the supported shapes. Comparing the same real inputs and upstream gradients at every eligible normalization in one update found zero local output or input-gradient differences. Full fusion nevertheless changed the second training loss and the final training state. The five-update development difference was +0.00114 nats/token, with a paired 95% document-bootstrap interval of −0.00259 to +0.00490. Use the training-state comparison when selecting a parity-preserving implementation. [Real-activation checks](kernel-audit/routing/rms-real.json) · [Native kernel](../../inkling_ordered_rms.cu) · [Pinned ATen mean kernel](https://github.com/pytorch/pytorch/blob/70d99e998b4955e0049d13a98d77ae1b14db1f45/aten/src/ATen/native/cuda/ReduceMomentKernel.cu)

The packed master representation still covers all 26,070,385,152 learned text values. Native FP4 forward and input-gradient products coexist with BF16 LoRA products, FP32 reductions and other higher-precision operations. The published 1 PFLOP/s rating for DGX Spark assumes hardware sparsity. Expert selection alone supplies no equivalent structured sparsity within each active matrix. No peak-utilization percentage was inferred for this N1X. [Inventory and checkpoint](RESULTS.md) · [NVIDIA DGX Spark specifications](https://www.nvidia.com/en-us/products/workstations/dgx-spark/)

On the reduced-width, fixed-three-pass fixture, a fresh-process resume with the trimmed and ordered-edge settings reproduced all 288 adapter tensors, the optimizer state and RNG. Its four-expert routing exercises the fallback for non-eight-way routing. The full-width training replay and fixed-weight comparison exercise the eight-way kernel. [Resume result](kernel-audit/routing/edges-trim-resume.json) · [Full-width routing parity](kernel-audit/routing/routing-parity.json) · [Fixed-weight inverse RMS parity](kernel-audit/routing/edges-parity.json)

The projection regression exposed a warmed-master copy failure caused by a CUDA event in the transpose cache. Copies now carry the persistent packed values and rebuild their derived buffers on first use. After the fix, the projection and merge regressions, reduced three-pass gradient and cache-boundary checks, packed reload, Granite routing, and all 20 kernel and benchmark unit tests passed. [Regression measurements](kernel-audit/routing/verification.json)

## Standalone inference

On the trained round-three checkpoint, the ordered routing comparison reduced median time to first token from **1.193 to 1.089 s** and increased prefill from **429 to 470 tokens/s**. Median decode throughput was **3.26 versus 3.28 tokens/s**, and median end-to-end latency was **10.73 versus 10.54 s**. Each implementation ran three alternating batch-one requests with a 512-token prompt and 32 generated tokens. The prefill uses grouped expert routing. Single-token decode uses the existing indexed expert path, and the standalone checkpoint has no LoRA adapters. All 1,800,522 sampled logits matched. [Individual requests and parity](kernel-audit/routing/inference.json)

Enabling both ordered routing and inverse RMS on the same checkpoint raised median prefill from **439 to 487 tokens/s**, with time to first token moving from **1.167 to 1.052 s**. Median decode was **3.24 versus 3.25 tokens/s** and end-to-end was **10.73 versus 10.59 s**. All 1,800,522 sampled logits matched again. With three requests per setting and overlapping decode observations, the evidence supports a prefill improvement. [Combined inference measurements](kernel-audit/routing/inference-rms.json)

## Related work and engineering priorities

NVIDIA Transformer Engine describes grouped linear layers that consume expert counts on device. This matters for rank-16 BF16 LoRA as well as FP4 base products. In two observed batches of 16,384 route assignments, only **202 and 200 of 256** statically allocated LoRA tiles held any active rows. Reading the final tile count once per layer and dropping the unused suffix raised throughput from **130.92 to 133.99 tokens/s**. All five training losses, final state hashes and development outputs matched. The three timed updates took **15.23–15.35 s**. A grouped implementation that accepts device-side extents could avoid the host synchronization too. The existing fixed-capacity candidate remains available for CUDA Graph capture. [Transformer Engine grouped GEMM](https://docs.nvidia.com/deeplearning/transformer-engine/features/mixture_of_experts/mixture_of_experts.html) · [Observed routes](kernel-audit/elementwise/expert-graph.json) · [Matched benchmark](kernel-audit/routing/training.json)

Moonshot's Block Attention Residuals implementation shows how to separate completed block states from the changing partial state. Inkling additionally uses the normalized stack as both keys and values, with multiple queries in some layers. Reusing normalized completed blocks is worth measuring only if the backward path preserves the contributions of every consumer. The RMS experiments illustrate the risk to shared residual gradients. For the static four-tap convolution, Dao-AILab supplies an FP32 CUDA depthwise implementation. Its applicability is narrower here because the local training path already has a custom input gradient and the static convolution accounts for 0.32 s of the measured forward. [Moonshot Attention Residuals](https://github.com/MoonshotAI/Attention-Residuals) · [Dao-AILab causal convolution](https://github.com/Dao-AILab/causal-conv1d) · [Existing input-gradient kernel](../../inkling_short_conv.py)

### Real sliding-attention comparison

The attention probe captured layer zero's actual round-one queries, keys, values, relative bias and learned sink on four 512-token sequences. The layer has 24 query heads, eight KV heads and 128 channels per head. To express the sink in scaled dot-product attention (SDPA), the candidate appends a zero key and value with the learned sink as its additive logit. Extra alignment positions are masked. The timed region includes this packing, the forward pass and all five input gradients. Seven timed repetitions per available backend alternated execution order. [Probe and inputs](../../inkling_attention_probe.py) · [Samples, output and gradient differences](kernel-audit/routing/attention.json)

| Attention core | Median forward + backward | Output relative L2 vs eager | Gradients |
|---|---:|---:|---|
| Released eager implementation | 32.87 ms | 0 | All five exact |
| SDPA math | 39.25 ms | 0.00296 | Differences from eager |
| SDPA memory-efficient | 21.38 ms | 0.00300 | Differences in all five |
| SDPA Flash / cuDNN | No supported kernel for this invocation | — | — |

The memory-efficient backend was **1.54×** faster for this attention core. Query and key gradient relative L2 differences were 0.00866 and 0.00960. The run retained the released attention for the matched full-model results. A parity-oriented replacement should preserve the released rounding of scaled scores, bias addition, sink normalization and BF16 probabilities before the value product. A model-quality claim for the alternative needs a separate training replay. [Attention measurements](kernel-audit/routing/attention.json) · [PyTorch SDPA backend selection](https://docs.pytorch.org/docs/stable/generated/torch.nn.attention.sdpa_kernel.html)

## Reproduction

Use the pinned runtime and model artifacts in the [Inkling instructions](../../INKLING.md). Set `BASE` to the initial packed checkpoint, `FINAL` to the trained adapter-free checkpoint, `ADAPTERS` to the trained round-one adapter snapshot, `DATA` to the retokenized corpus and `OUT` to a fresh results directory.

```bash
set -eu
bash build.sh
bash build_cutlass.sh
export NVFP4_BACKEND=hybrid CUBLAS_WORKSPACE_CONFIG=:4096:8 INKLING_CUDA_BUDGET_GIB=84
export INKLING_GROUPED_EXPERTS=1 INKLING_FUSED_SWIGLU=lookup-scalar INKLING_RELATIVE_BIAS=1
export INKLING_SHORT_CONV_DX=1 INKLING_FUSED_ROW_SCALE=1 INKLING_COMPACT_EXPERT_ACTIVATION=1
export INKLING_NATIVE_TRANSPOSE=1 INKLING_FUSED_RMS=0
bench() {
  python inkling_train.py bench --model "$BASE" --data "$DATA" --out "$OUT/$1" \
    --steps 5 --verify-bench-state --bench-dev --microbatch 4 --loss-chunk-rows 256 \
    --checkpointing --checkpoint-regions "$2"
}
export INKLING_FUSED_COMBINE=0 INKLING_TILED_ADAPTER=compact
bench control mixers
export INKLING_FUSED_COMBINE=ordered
bench ordered mixers
export INKLING_TILED_ADAPTER=epilogue
bench epilogue mixers
bench residuals residuals
INKLING_FUSED_RMS=ordered bench rms mixers
INKLING_FUSED_RMS=ordered-edges bench edges residuals
INKLING_TILED_ADAPTER=epilogue-trim INKLING_FUSED_RMS=ordered-edges bench trimmed residuals
python inkling_profile.py backward --model "$BASE" --data "$DATA" --out "$OUT/backward" \
    --checkpoint-regions residuals --loss-chunk-rows 256
INKLING_FUSED_RMS=ordered python inkling_rms_probe.py --model "$BASE" --data "$DATA" --out "$OUT/rms-real.json"
python -m unittest test_inkling_route test_inkling_elementwise test_inkling_grouped test_inkling_backward test_inkling_benchmark
python inkling_decode_compare.py --feature routing-rms --model "$FINAL" --data "$DATA" \
    --new-tokens 32 --repeats 3 --out "$OUT/inference-rms.json"
python inkling_attention_probe.py --model "$BASE" --adapters "$ADAPTERS" --data "$DATA" \
    --out "$OUT/attention.json" --layer 0 --repeats 7
```

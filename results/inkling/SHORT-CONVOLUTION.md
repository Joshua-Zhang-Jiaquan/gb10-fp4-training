# Four-tap convolution and full-update audit on RTX Spark N1X

The fixed-three-pass Inkling trainer reached **246.05 predicted tokens/s** after CUDA Graph capture on RTX Spark N1X, up from **232.52** in a fresh control. The same 16 batches produced identical losses, final adapters, optimizer and CUDA RNG state, development document losses, prompt records and sampled logits. The new rate is **3.90×** the original 63.03 tokens/s. Reaching 315.15 requires another **1.83 s per update**, from 8.32 s to 6.50 s. [Step timings and digests](kernel-audit/short-conv/graph-steps.json) · [State comparison](kernel-audit/short-conv/graph.json)

## Full trainer

The matched control uses the [grouped NVFP4 epilogue and register packing](GROUPED-GAIN.md). Both new runs used 2,048 predicted positions per optimizer update, microbatch four, length 512, the same packed masters, BF16 rank-16 adapters and the fixed three passes. The selected process ran first. Each process used two eager updates and captured on update three. The headline rate divides total targets by total elapsed time for updates 4–16. The whole invocation includes setup, warmup, capture, state hashing and development evaluation. This pair gives a within-run timing distribution and one process per configuration.

| Configuration | After capture, tokens/s | Including capture, tokens/s | All 16, tokens/s | Capture, s | Invocation, s | Peak allocated, GiB |
|---|---:|---:|---:|---:|---:|---:|
| Prior convolution | 232.52 | 226.99 | 218.90 | 2.96 | 211.01 | 68.42 |
| Fused convolution | 246.05 | 240.27 | 232.02 | 2.81 | 202.23 | 68.42 |

Both processes reached **1.83833 development nats/token** on 15,360 targets, with 6/8 scored prompts. The paired change was zero on every document. The earlier standalone round-three checkpoint reached 1.75759 held-out nats/token versus 1.90349 for the official mixed release and 1.97408 for untrained packed weights. It scored 4/8 prompts versus 5/8 and 7/8 respectively. The present experiment repeated training updates and development evaluation. The held-out numbers come from the completed three rounds. [Development and paired intervals](kernel-audit/short-conv/development.json) · [Held-out quality and conversion stages](RESULTS.md)

## Why output storage mattered

The static four-tap depthwise convolution ran 176 times across 88 physical modules. At each call the probe used the actual input, weight and mask and checked a seeded output gradient. The custom forward accumulates taps in FP32, adds the unmasked residual, scales by 1/√5, and rounds to the caller dtype. For unmasked training, a single backward edge adds the skip and convolution input gradients in FP32 before autograd converts to the caller dtype. Other masks retain separate gradient edges. Cached decoding uses the original implementation. The earlier joined prototype rounded the combined gradient in the kernel and failed a synthetic gradient check. [Kernel and dispatch](../../inkling_short_conv.py) · [GPU tests](../../test_inkling_backward.py)

Contiguous fused output reproduced the reference convolution values on captured inputs, yet the first full-update loss changed. Forcing the ordinary PyTorch result into contiguous storage reproduced the fused contiguous run at **every one of 68 recorded module outputs and sampled logits**. The first recorded value difference relative to the reference was **model.layers.0.self_attn.v_proj.norm**. Preserving time-adjacent storage in the logical batch × time × channel result restored all recorded values and exact training replay. This experiment isolates the storage change. It does not identify a particular low-level reduction instruction in the consumer. [Stride-only intervention](kernel-audit/short-conv/layout-witness.json) · [First per-call comparison](kernel-audit/short-conv/call-sites.json) · [Final per-call comparison](kernel-audit/short-conv/final-sites.json)

| Five-update eager trial | Warm tokens/s | Exact replay | Dev nats/token |
|---|---:|---|---:|
| Control | 229.54 | Yes | 1.92267 |
| Contiguous output, unfused residual | 233.32 | No | 1.92455 |
| Contiguous output, split residual gradient | 239.47 | No | 1.92455 |
| Contiguous output, early BF16 gradient store | 245.34 | No | 1.92420 |
| Contiguous output, corrected FP32 gradient | 240.55 | No | 1.92455 |
| Reference layout, unfused residual | 231.35 | Yes | 1.92267 |
| Reference layout, split residual gradient | 237.08 | Yes | 1.92267 |
| Reference layout, tiled joined gradient | 240.85 | Yes | 1.92267 |
| Reference layout, rowwise joined gradient | 241.30 | Yes | 1.92267 |

The warm eager rate covers updates 3–5. The 16-update graph replay confirmed the fastest exact eager configuration. [Control and selected eager state](kernel-audit/short-conv/layout-joined.json) · [Corrected contiguous gradient](kernel-audit/short-conv/joined-fp32.json)

| Channels | Reference fwd + dx, ms | Split, ms | Joined rowwise, ms | Joined tiled, ms |
|---:|---:|---:|---:|---:|
| 1024 | 1.213 | 0.664 | 0.879 | 0.676 |
| 2304 | 4.842 | 2.275 | 1.598 | 0.731 |

The next probe collected incoming gradients from the actual chunked objective and grouped them by tensor shape and stride. Every mode reproduced the caller gradient on one representative per observed signature. The isolated medians use nine timing trials. [Actual incoming gradients and trial samples](kernel-audit/short-conv/gradient-layouts.json)

| Channels | Incoming gradient strides | Calls | Reference dx, ms | Joined rowwise, ms | Joined tiled, ms |
|---:|---|---:|---:|---:|---:|
| 2304 | [1179648, 2304, 1] | 96 | 1.775 | 0.528 | 0.606 |
| 1024 | [524288, 1024, 1] | 80 | 0.427 | 0.499 | 0.303 |

## Infrastructure and remaining kernels

| Eager phase | Control, s | Fused, s |
|---|---:|---:|
| Model forward | 3.82 | 3.55 |
| Vocabulary objective | 0.18 | 0.18 |
| Backward | 5.14 | 5.06 |
| AdamW | 0.05 | 0.05 |

| Inclusive forward module time | Control, s | Fused, s |
|---|---:|---:|
| InklingExperts | 1.125 | 1.117 |
| Inkling2LoopSlidingAttention | 0.931 | 0.902 |
| Inkling2LoopBlockAttentionResidual | 0.400 | 0.429 |
| Inkling2LoopMessageGate | 0.417 | 0.390 |
| Inkling2LoopShortConvolution | 0.331 | 0.172 |
| Inkling2LoopDynamicShortConvolution | 0.065 | 0.063 |

| Leading backward node in the selected run | Calls | Accumulated event time, ms |
|---|---:|---:|
| TiledProjectionBackward | 96 | 571.8 |
| GroupedBaseBackward | 96 | 467.8 |
| ResidualAttentionBackward | 120 | 411.6 |
| MulBackward0 | 864 | 344.5 |
| BmmBackward0 | 592 | 336.5 |
| PerHeadGradientBackward | 80 | 248.1 |

Forward module intervals can nest. The backward profile and the CUDA graph counts came from separate instrumented runs. A retained three-update benchmark graph exposed **49,118 → 46,830 total nodes** and **47,245 → 44,957 kernel nodes** per captured update. The inventory records CUDA driver kernel symbols without CUPTI. Counts describe launch structure. They do not measure occupancy, GPU utilization or duration. [Control graph](kernel-audit/short-conv/nodes-control.json) · [Selected graph](kernel-audit/short-conv/nodes-selected.json) · [Full update](kernel-audit/short-conv/update-components.json) · [Control update](kernel-audit/short-conv/control-components.json) · [Backward breakdown](kernel-audit/short-conv/backward-selected.json) · [Control backward](kernel-audit/short-conv/backward-control.json)

Under the trainer's 68 GiB allocator budget, rematerializing message-gate intermediates gave **225.96 → 239.37 tokens/s** with the new convolution and **65.09 → 65.10 GiB** peak allocated. Five losses and the final state matched between the two capped configurations. An uncapped graph used 68.42 GiB. The separate fresh-process resume test reproduced all 288 adapter tensors plus optimizer and RNG on its reduced three-pass fixture. All 45 GPU regression tests passed. Enabling the training wrapper on the standalone round-three checkpoint reproduced all **3,601,044** sampled logits at batch two with a 2,048-token prompt. This experiment makes no inference-speed claim. [Capped full updates](kernel-audit/short-conv/limited.json) · [Saved storage](kernel-audit/short-conv/saved-tensors.json) · [Control storage](kernel-audit/short-conv/control-saved.json) · [Resume](kernel-audit/short-conv/resume.json) · [GPU tests](kernel-audit/short-conv/regression.txt) · [Standalone inference](kernel-audit/short-conv/standalone.json)

## Dynamic key/value convolution

The first full-attention layer provided real projected tap weights, frozen static weights and BF16 input activations for a separate forward experiment. The Triton kernel computed each four-tap sum directly. Timings exclude the learned projection that supplies dynamic weights in both methods. Nine synchronized trials per method were interleaved. These microbenchmarks cover two module calls and BF16 output rounding. They do not establish backward or full-training equivalence. [Probe](../../inkling_dynamic_conv_probe.py) · [Per-variant trial samples](kernel-audit/short-conv/dynamic-forward.json)

| Captured call | Shape | Eager reference, ms | Serial four-tap, 256 channels/tile, ms | Different output values |
|---|---|---:|---:|---:|
| model.layers.5.self_attn.k_proj.sconv | [4, 512, 1024] | 2.290 | 0.029 | 0 |
| model.layers.5.self_attn.v_proj.sconv | [4, 512, 1024] | 2.052 | 0.036 | 0 |

A separate trainer policy checkpoints just the dynamic K/V convolutions using the original differentiable forward, keeping the fused forward prototype outside training. Dynamic-convolution-owned unique storage at the backward boundary changed from **1.002 to 0.203 GiB**. Across the whole model, total unique saved storage changed from **36.40 to 35.46 GiB**. The 68 GiB trainer allocator rejected the dynamic-only checkpoint policy. The gate-rematerialization policy completed at this limit. [Allocator diagnostic](kernel-audit/short-conv/limited-dynamic-error.txt) [Saved tensors](kernel-audit/short-conv/dynamic-saved.json) · [Recomputation profile](kernel-audit/short-conv/dynamic-components.json)

## What to optimize next

1. **Measure expert adapter backward and grouped scheduling separately.** The model used 192 grouped native forward and input-gradient products and 587 dense projection calls in the instrumented update. The grouped base wrappers consumed 0.99 s including packing and scale handling. A reference-matched improvement to this entire interval alone cannot close the current 1.83 s gap. The rank-16 adapter has its own backward contraction and gradient accumulation. Replay real expert counts including empty and partial tiles, keep the per-expert summation order, and benchmark the entire optimizer step. NVIDIA describes how the grouped scheduler assigns tiles across problems. [Grouped scheduler](https://github.com/NVIDIA/cutlass/blob/main/media/docs/cpp/grouped_scheduler.md) · [Existing adapter experiments](ADAPTER-KERNELS.md)
2. **Reduce sliding-attention memory traffic.** Sliding attention took 0.90 s inclusive in forward and held 8.98 GiB of unique saved storage. FlashAttention-2's partitioning and reduction of non-matrix work motivate testing a fused backward for Inkling's sink and relative bias. Keep the model's own BF16 rounding points, learned sinks, grouped KV and bias gradients in the comparison. Prior local attention variants changed the update trajectory. [FlashAttention-2](https://arxiv.org/abs/2307.08691) · [Local attention trials](SLIDING-ATTENTION.md)
3. **Target saved storage by owner.** Expert operations held 12.64 GiB and dynamic K/V convolution held 1.00 GiB at the backward boundary. The dynamic convolution materializes windows and per-token tap weights; replay those inexpensive values before recomputing any expert GEMM. The capped run above quantifies the tradeoff for message gates. [PyTorch selective activation checkpointing](https://pytorch.org/blog/activation-checkpointing-techniques/) · [Saved storage and lifetimes](kernel-audit/short-conv/saved-tensors.json)
4. **Keep graph structure and hardware time as distinct measurements.** Pair the kernel-symbol inventory with event times, reference-gradient checks and full-update throughput. When node-level CUPTI timing is available on this machine, use a separate profiler process. NVIDIA documents the overhead of tracing individual graph nodes. Dao-AILab's causal convolution also explicitly dispatches on strides, including the gradient layout. [Nsight Systems graph tracing](https://docs.nvidia.com/nsight-systems/UserGuide/index.html) · [Dao-AILab causal-conv1d](https://github.com/Dao-AILab/causal-conv1d/blob/main/causal_conv1d/causal_conv1d_interface.py) · [PyTorch numerical accuracy](https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html)

On eager update two, 779 native projection calls submitted 39.31 trillion shape-derived operations when a multiply-add counts twice. Their CUDA event wrapper intervals totaled 1.070 s, or 36.73 submitted TFLOP/s over those intervals. Amortizing that projection work over a 8.32 s warm full update gives 4.72 TFLOP/s for this subset of operations. Neither calculation measures total executed instructions. NVIDIA quotes 1 PFLOP for DGX Spark at theoretical FP4 throughput with hardware sparsity. This N1X workload uses dense matrices for the routed experts and includes other precisions in the optimizer step. [Native trace](kernel-audit/short-conv/training-trace.json) · [Shape-derived operation counts](kernel-audit/short-conv/training-native-summary.json) · [NVIDIA DGX Spark specifications](https://www.nvidia.com/en-us/products/workstations/dgx-spark/)

Native FP4 Tensor Cores handle supported base projection GEMMs. The new convolution uses FP32 tap accumulation and BF16 outputs where requested. Adapters, attention, reductions and AdamW consume other precisions. The packed checkpoint already accounts for all 26,070,385,152 learned text values in 693 masters; storage coverage and Tensor Core utilization are different measurements. N1X under ARM64 WSL2 supplied all timings here. [Disassembly](native-instructions.txt) · [Checkpoint manifest](full/final-checkpoint.json)

## Related FP4 training work

Four Over Six evaluates two scale candidates per NVFP4 block. A local merge experiment could compare that rule against the current scale refit with identical live adapters, stochastic-rounding seeds and development documents. This tests retained learning after a merge. The paper's pretraining improvement gives no speed estimate for this loop. [Four Over Six](https://arxiv.org/abs/2512.02010)

The published fp4-train kernels offer stochastic rounding and optional per-element FP32 error feedback. A full residual for this text backbone would require about 97.1 GiB before the packed weights or activations. That makes unrestricted error feedback impractical at this workload's memory limit. Compare error feedback on a selected family of matrices if merge loss becomes the dominant quality issue. NVIDIA's DGX Station playbook uses a mixed recipe with the final four layers in BF16. Our deliverable stores every learned text weight in NVFP4. [fp4-train kernel and residual API](https://huggingface.co/kernels/phanerozoic/fp4-train) · [NVIDIA DGX Station recipe](https://github.com/NVIDIA/dgx-spark-playbooks/blob/main/nvidia/station-nvfp4-pretraining/README.md)

## Reproduction

Use the pinned Torch, Triton and Transformers environment, prepared dataset and local checkpoints from [INKLING.md](../../INKLING.md). Use the existing native library builds. Triton JIT-compiles the four-tap kernels. The CUDA graph inventory uses the environment's cuda-python driver bindings. BASE names the untrained packed checkpoint, FINAL the round-three standalone checkpoint, and DATA the local splits. Give each run a fresh output directory.

```bash
bash build.sh
INKLING_BUILD_GROUPED_VARIANTS=1 bash build_cutlass.sh
source results/inkling/kernel-audit/short-conv/selected.env
bench=(bench --model "$BASE" --data "$DATA" --microbatch 4 --loss-chunk-rows 256 --verify-bench-state --bench-dev)
INKLING_SHORT_CONV=dx python inkling_train.py "${bench[@]}" --cuda-graph --steps 16 --out "$OUT/control"
python inkling_train.py "${bench[@]}" --cuda-graph --steps 16 --out "$OUT/selected"
python inkling_timings.py training "$OUT/control" "$OUT/selected" --verify-replay --out "$OUT/paired.json"
python inkling_train.py bench --model "$BASE" --data "$DATA" --microbatch 4 --loss-chunk-rows 256 --cuda-graph --graph-inventory --steps 3 --out "$OUT/nodes"
for flag in --layout-witness --gradient-layouts; do
  python inkling_short_conv_probe.py --model "$BASE" --data "$DATA" "$flag" --out "$OUT/${flag#--}.json"
done
python inkling_short_conv_probe.py --model "$BASE" --data "$DATA" --modes layout layout-joined tiled --out "$OUT/calls.json"
python inkling_decode_compare.py --feature short-conv --model "$FINAL" --data "$DATA" --batch 2 --prompt-tokens 2048 --parity-only --out "$OUT/logits.json"
python inkling_dynamic_conv_probe.py --model "$BASE" --data "$DATA" --out "$OUT/dynamic-forward.json"
python inkling_train.py "${bench[@]}" --checkpointing --checkpoint-regions dynamic-conv --cuda-budget-gib 68 --steps 5 --out "$OUT/dynamic-cap"
source results/inkling/kernel-audit/short-conv/memory.env
python inkling_train.py "${bench[@]}" --cuda-budget-gib 68 --steps 5 --out "$OUT/capped"
```

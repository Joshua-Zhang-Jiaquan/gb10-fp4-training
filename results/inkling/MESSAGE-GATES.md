# Inkling inter-pass message-gate training on N1X

The selected configuration reached **227.70 predicted tokens/s** after CUDA Graph capture versus **224.54** in the fresh control. Including capture, the rates were **222.53 versus 219.55**. Each of the 16 updates used four 512-target sequences, rank-16 adapters and the same native NVFP4 masters. All losses, final adapter and optimizer state, RNG, development document losses, prompt records and sampled logits matched. Steady replay is **3.61×** the original 63.03 tokens/s. The 315.15 tokens/s target requires reducing the 2,048-token update from 8.99 to 6.50 s. [Matched graph comparison](kernel-audit/message-projection/graph.json) · [Per-update timings and digests](kernel-audit/message-projection/graph-steps.json)

| 16-update graph runs | Control | Selected |
|---|---:|---:|
| Updates 4–16 after capture, predicted tokens/s | 224.54 | 227.70 |
| Updates 3–16 including capture, predicted tokens/s | 219.55 | 222.53 |
| All 16 updates including eager warmups, predicted tokens/s | 211.07 | 215.41 |
| Full invocation including setup and development evaluation, seconds | 220.06 | 214.23 |

The selected graph ran first, reversing the five-update control-first order. During updates 4–16 the one-second NVIDIA telemetry samples gave median SM clocks of 2496 and 2496 MHz for control and selected, and GPU-busy readings of 89% and 89%. These readings describe device activity. They do not measure Tensor Core occupancy, DRAM bandwidth or the fraction of FP4 peak. [Time series by update](kernel-audit/message-projection/telemetry.json)

## Gate implementation

The model applies two independent RMS normalizations, projects their concatenated values to rank 64, then computes two frozen FP32 projections and mixes the hidden state and previous-pass message. The selected `gate-edges` mode computes strided row sums with the pinned reduction order and writes each inverse-gradient contribution in a single pointwise kernel. It keeps the direct activation and inverse gradient as separate autograd edges. One captured gate had eight saved full-width FP32 references, backed by **four distinct storages**. Three references each pointed to the hidden and message states. The other two held the forget and gain projection outputs. [CUDA rows](../../inkling_gate_rows.cu) · [Autograd implementation](../../inkling_message.py) · [Captured gate, gradients, strides, storage IDs and timings](kernel-audit/message-projection/final-probe.json)

| Five-update eager runs, updates 3–5 timed | Predicted tokens/s | Peak allocated GiB | Compared with control |
|---|---:|---:|---|
| Previous selected kernel | 219.27 | 68.42 | Reference |
| Ordered strided inverse and fused inverse gradient | 223.73 | 68.42 | Exact |
| Compute both normalized gate inputs in one launch | 223.34 | 68.42 | Exact |
| Recompute both frozen projections in backward | 219.40 | 65.09 | Exact |
| Strided inverse and projection recomputation | 220.52 | 65.09 | Exact |
| Combine the complete gate gradient | 228.48 | 68.42 | Loss first differs at update 2 |
| Complete gate gradient and recomputation | 226.32 | 65.09 | Loss first differs at update 2 |

Combining all three FP32 gradient contributions gave the highest five-update throughput at **228.48**. Its isolated output and both input gradients matched on the recorded gate. In a second diagnostic, two gate calls shared the same hidden and message inputs, producing 2,119,813 differing hidden-gradient entries and 2,082,901 differing message-gradient entries against the separate-edge control. In the full trainer the second loss differed. The development change after five updates was +0.00479 nats/target and the scored prompts changed from 6/8 to 6/8. The complete-gradient modes remain experimental. Dense projection rounding and shared-input accumulation both matter when evaluating a new epilogue. [Development outcomes and paired intervals](kernel-audit/message-projection/development.json) · [Whole-gate comparison](kernel-audit/message-projection/whole-gate.json) · [CUTLASS epilogue fusion](https://docs.nvidia.com/cutlass/latest/media/docs/operators/tutorials/001_gemm_with_fused_epilogue.html)

## Running with less memory

The `gate-remat` configuration saves the rank-64 input and regenerates both FP32 outputs during backward. The full trainer ran at **220.52 tokens/s**, versus 219.27 for the control, and reduced peak allocated memory from **68.42 to 65.09 GiB**. Under a **68 GiB PyTorch allocator limit**, the control exhausted its allocation budget after one completed update. The recomputing configuration completed all five updates and matched the unrestricted control's final state. The experiment used the same batch and sequence length in both runs. [Allocator-limit trial](kernel-audit/message-projection/allocator-limit.json) · [Matched memory and throughput](kernel-audit/message-projection/gate-remat.json) · [Selective activation recomputation](https://arxiv.org/abs/2205.05198)

Immediately before backward, storage referenced by saved tensors throughout the model totaled 36.40 GiB in the control, 36.40 GiB in the speed configuration and 33.08 GiB with recomputation. The table attributes storage to the message gates at that point.

| Configuration | Logical saved GiB | Unique storage referenced by gate GiB | Exclusive to gate family GiB |
|---|---:|---:|---:|
| original | 13.66 | 6.21 | 6.21 |
| selected | 13.66 | 6.21 | 6.21 |
| rematerialized | 10.33 | 2.88 | 2.88 |

Shared storage appears in each owning family's unique count. The global unique total counts it once. These measurements describe saved autograd tensors before backward. The allocator peak also includes temporary workspaces and gradients. [Control storage](kernel-audit/message-projection/saved-native-joined.json) · [Selected storage](kernel-audit/message-projection/saved-tensors.json) · [Recomputing storage](kernel-audit/message-projection/saved-gate-remat.json) · [Selected full-update profile](kernel-audit/message-projection/update-components.json)

## Where training still spends time

The selected configuration finished sooner on 13 of 13 paired replay updates. A separately instrumented eager update spent 3.88 s in forward, 0.17 s computing the objective, 5.21 s in backward and 0.05 s in the optimizer. Backward hooks in a second run attributed these CUDA stream intervals to the forward modules that created the autograd nodes.

| Forward module owning backward nodes | Summed backward intervals, s |
|---|---:|
| InklingExperts | 1.378 |
| Inkling2LoopSlidingAttention | 1.048 |
| Inkling2LoopMessageGate | 0.549 |
| outside measured modules | 0.446 |
| Inkling2LoopBlockAttentionResidual | 0.373 |

| Autograd node across all modules | Calls | Summed intervals, s |
|---|---:|---:|
| GroupedBaseBackward | 96 | 0.569 |
| TiledProjectionBackward | 96 | 0.563 |
| ResidualAttentionBackward | 120 | 0.416 |
| ToCopyBackward0 | 1220 | 0.326 |
| MulBackward0 | 864 | 0.322 |

The instrumented backward lasted 5.38 s. Each interval includes host dispatch gaps and any nested kernel work. The two tables are different groupings of the same events. [Backward by module and operator](kernel-audit/message-projection/backward.json) · [Forward and update breakdown](kernel-audit/message-projection/update-components.json)

The expert path spent 1.20 s in forward. A second profile separated the grouped FP4 wrappers by direction. The 96 forward products took 0.548 s and 96 input-gradient products took 0.572 s. Within these intervals, activation packing took 0.158 s and row scaling took 0.198 s, together 32% of grouped wrapper time. The 587 dense row-scale calls took 0.043 s. [Projection intervals by family and direction](kernel-audit/message-projection/projection-detail.json)

One candidate is to apply the activation row gain in the grouped GEMM epilogue. The current implementation rounds the base product to BF16 before applying the gain and rounds again afterward. The epilogue must reproduce both conversions to qualify for the exact configuration. The row-scale measurement gives the size of the separate stage across all projections. [Grouped projection](../../inkling_grouped.py) · [Row scaling](../../inkling_weights.py) · [CUTLASS grouped epilogue example](https://github.com/NVIDIA/cutlass/blob/v4.3.5/examples/79_blackwell_geforce_gemm/79d_blackwell_geforce_nvfp4_grouped_gemm.cu)

The static short-convolution module, including its residual path, occupied 0.31 s. It still calls grouped PyTorch convolution on a transposed view. Dao-AILab's CUDA path supports the four-tap width and aligned channel-last views compatible with this training shape. A comparison should capture the actual FP32 convolution output, boundary tokens and input gradient, then time the full update. Effective memory bandwidth requires measured bytes and elapsed time. The sampled GPU-busy counter supplies neither. [Local forward and backward](../../inkling_short_conv.py) · [Upstream supported layouts](https://github.com/Dao-AILab/causal-conv1d/blob/main/csrc/causal_conv1d.cpp) · [CUDA bandwidth measurements](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)

## Reproduction

Use the pinned model, data and runtime in [INKLING.md](../../INKLING.md) and build the CUDA code with `bash build.sh`. BASE is the initial local packed checkpoint and FINAL is the round-three adapter-free checkpoint. Choose fresh output directories. The selected gate implementation retained all 1,800,522 sampled round-three inference logits. The reduced full-depth fixture passed fresh-process resume verification, and 42 GPU regression tests passed. [Inference parity](kernel-audit/message-projection/standalone.json) · [Resume](kernel-audit/message-projection/resume.json) · [GPU tests](kernel-audit/message-projection/regression.txt)

```bash
source results/inkling/kernel-audit/attention-tiles/selected.env
bench=(bench --model "$BASE" --data "$DATA" --microbatch 4 --loss-chunk-rows 256 --verify-bench-state --bench-dev)
python inkling_train.py "${bench[@]}" --cuda-graph --steps 16 --out "$OUT/control"
source results/inkling/kernel-audit/message-projection/selected.env
python inkling_train.py "${bench[@]}" --cuda-graph --steps 16 --out "$OUT/selected"
python inkling_timings.py training "$OUT/control" "$OUT/selected" --verify-replay --out "$OUT/compare.json"
python inkling_gate_probe.py --model "$BASE" --data "$DATA" --out "$OUT/gate.json"
python inkling_profile.py update --model "$BASE" --data "$DATA" --out "$OUT/profile" --checkpoint-every 0 --loss-chunk-rows 256 --saved-tensors --projection-phases
python inkling_profile.py backward --model "$BASE" --data "$DATA" --out "$OUT/backward" --checkpoint-every 0 --loss-chunk-rows 256
python inkling_decode_compare.py --feature gate-projection --model "$FINAL" --data "$DATA" --parity-only --out "$OUT/parity.json"
source results/inkling/kernel-audit/message-projection/memory.env
python inkling_train.py "${bench[@]}" --steps 5 --cuda-budget-gib 68 --out "$OUT/recompute"
```

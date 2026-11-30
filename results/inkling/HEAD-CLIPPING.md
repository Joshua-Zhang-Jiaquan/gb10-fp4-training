# Per-head clipping, message gates and CUDA Graphs on N1X

The fixed-three-pass Inkling training run reached **216.26 predicted tokens/s** over 14 warm updates, versus **204.30** in the fresh control (+5.9%). Peak allocated memory changed from **69.10 to 68.42 GiB**, and p95 warm update time changed from 10.10 to 9.57 s. This is **3.43×** the original 63.03 tokens/s. Reaching the 315.15 target requires another 1.46×, or 2.97 s less per 2,048-target update. The hardware was RTX Spark N1X under ARM64 WSL2. Direct DGX Spark GB10 measurements remain outstanding. [Matched 16-update trial](kernel-audit/grouped-scale/sustained.json) · [Individual updates, development scores and state digests](kernel-audit/grouped-scale/sustained-steps.json)

## Five-update decisions

| Change from previous selected recipe | Predicted tokens/s | Peak allocated GiB |
|---|---:|---:|
| Previous selected configuration | 204.97 | 69.11 |
| Write activation scales in CUTLASS layout | 205.35 | 69.10 |
| Fixed expert tile capacity | 205.20 | 69.12 |
| Join the two normalized message-gate inputs | 207.58 | 69.10 |
| Joined inputs and ordered CUDA gate derivative | 210.27 | 69.10 |
| Fused pointwise head clipping with ATen reductions | 207.69 | 69.09 |
| Full CUDA per-head clipping and derivative | 212.16 | 68.42 |
| Selected gate and head-clip kernels together | 215.96 | 68.42 |

Each row used the same 2,048 targets per update, rank-16 adapters, seed and packed checkpoint. Throughput uses updates 3–5. All rows reproduced all update losses, final adapters and optimizer, CUDA RNG, 30 development document losses, eight prompt records and sampled logits. In the subsequent 16-update comparison, the selected configuration ran first, reversing the order of the initial trials. Both 16-update runs reproduced the same trajectory and final development loss of **1.838334 nats/target**. The five-update results alone give little precision for sub-percent changes. Direct scales and fixed-capacity eager execution remain optional. [Direct scales](kernel-audit/grouped-scale/training.json) · [Fixed capacity](kernel-audit/grouped-scale/fixed-eager.json) · [Gate derivative](kernel-audit/grouped-scale/gate-native.json) · [Pointwise clipping](kernel-audit/grouped-scale/clip-1.json) · [Native clipping](kernel-audit/grouped-scale/clip-native.json) · [Combined trial](kernel-audit/grouped-scale/combined.json)

## Kernel changes

**Per-head clipping.** Inkling applies a learned scale before clipping the L2 norm of its query, key and relative-position vectors. For widths 16 and 128, one CUDA kernel now scales the input, reduces its FP32 squared norm, applies the clamp and writes the requested BF16 or FP32 output. Backward recomputes the row values, including the norm, and computes the gradient dot product in the same warp. It preserves the zero-norm case, reciprocal derivative and the intermediate rounding in the pinned PyTorch implementation. At width 128 each lane reduces four consecutive values before the warp reduction. The native path ran 192 forward and backward calls in 0.053 s in the selected profile. The plain unweighted key-vector clip still uses the original implementation. Extending the same reduction to that path is a measurable next experiment. The generic pointwise candidate kept the two reductions in ATen. Both candidates matched the small tests and the full model. On six seeded training shapes the native forward-plus-backward speed ratio versus eager ranges from 1.98× to 10.34×. At batch four, 512 positions, 24 heads and width 128, the BF16 case reduced additional peak PyTorch allocation from 108.9 to 24.0 MiB for forward and backward. [CUDA implementation](../../inkling_head_clip.cu) · [Per-shape timings and exact gradients](kernel-audit/grouped-scale/head-clipping.json) · [Pinned norm derivative](https://github.com/pytorch/pytorch/blob/70d99e998b4955e0049d13a98d77ae1b14db1f45/torch/csrc/autograd/FunctionsManual.cpp) · [Pinned reciprocal derivative](https://github.com/pytorch/pytorch/blob/70d99e998b4955e0049d13a98d77ae1b14db1f45/tools/autograd/derivatives.yaml)

**Message gates.** The forward kernel applies each inverse RMS to the corresponding hidden or message vector and writes both normalized halves directly into the down-projection input dtype. The native backward kernel reads the upstream gradients once to compute both the direct input derivative and the derivative of each inverse. The separate autograd edges retain the order in which the rest of the loop contributes to a shared input. The implementation supports strided hidden and message tensors. [Python dispatch and forward kernel](../../inkling_message.py) · [Ordered CUDA reducer](../../inkling_ordered_rms.cu) · [Joined inputs alone](kernel-audit/grouped-scale/gate-training.json)

**NVFP4 expert packing.** Each token's 16-value blocks use the same E2M1 and UE4M3 scale-selection code in both packers. The direct variant finds the token's expert and writes scales in the CUTLASS SFA layout during quantization. All three real routing shapes matched payload bytes, gains and every active scale byte. Explicit rearrangement alone took 0.029–0.050 ms per grouped projection in the isolated probe. The full-step gain measured only 0.19%. The selected recipe keeps the existing packer. [Measured histogram and timing samples](kernel-audit/grouped-scale/packing.json) · [Shared FP4 quantizer](../../inkling_pack.cuh) · [Grouped projection](../../inkling_grouped.cu) · [NVIDIA SM120 grouped NVFP4 example](https://github.com/NVIDIA/cutlass/blob/v4.3.5/examples/79_blackwell_geforce_gemm/79d_blackwell_geforce_nvfp4_grouped_gemm.cu)

## Unweighted key clipping follow-up

The selected configuration uses the released unweighted key clip. A follow-up ran the existing native head kernel with a cached all-ones FP32 scale across five fixed-workload updates. The shape was always [4, 512, 8, 128]. In 200 of 240 calls the sequence dimension had unit stride. Only 40 calls had contiguous head channels. For the first example of each layout, the contiguous candidate reproduced the forward values and the input gradient for an all-ones upstream gradient. Five-update training tested the whole path, including the layout seen by the consumer.

| Key clip | Warm predicted tokens/s | Five-update comparison |
|---|---:|---|
| Selected eager control | 215.96 | Reference |
| Contiguous result | 217.50 | First different loss at update 1, state matched: False |
| Restore the input strides | 218.01 | First different loss at update 1, state matched: False |

The test created contiguous input with `x.contiguous()`, invoked `NativeHeadClip.apply(input, ones, threshold)` and, for the second candidate, restored strided output with `torch.empty_like(x).copy_(output)`. Both candidates fell back to the released clip in evaluation. A further diagnostic replayed the original forward and measured the candidate on each of its 48 real inputs. 33 calls produced different BF16 values, with 139 differing entries in total. The first-example input-gradient checks used an all-ones upstream gradient. Both candidates changed the training trajectory and were excluded from the selected configuration. [Layouts, gradient comparisons, throughput and development replay](kernel-audit/grouped-scale/plain-key.json)

## Training infrastructure

The trimmed expert layout reads one GPU scalar per routed layer to allocate its tile map. For graph capture the ordered adapter now allocates up to `ceil(rows/128) + experts - 1` tiles. GPU-generated bounds identify the active tiles. Trailing entries are padding, so the captured graph can reuse the same buffers as routing counts change. The scalar read and its host synchronization disappear. A five-update graph replay matched every loss and the final training state. The 16-update graph harness repeated this check on the selected gate and clipping kernels. [Five-update graph](kernel-audit/grouped-scale/graph.json) · [16-update graph](kernel-audit/grouped-scale/graph-long.json) · [PyTorch CUDA Graphs](https://docs.pytorch.org/docs/stable/notes/cuda.html#cuda-graphs)

The normal trainer supports `--cuda-graph`. Initialization, warmups and capture share one CUDA stream so the grouped scale cache is ready when capture begins. It runs the first two updates of each process eagerly, including the native trace on update 2 of a fresh round. It captures update 3 and replays it with new token and target rows on every subsequent update. The capture step took 12.30 s in total, including 2.91 s in graph capture. Counting that step, the graph trainer ran at **214.55 tokens/s** versus **216.26** for eager over updates 3–16. For updates 4–16 alone the graph trainer ran at **219.42** versus **216.31**. The benchmark invocation including setup, state hashing and development evaluation took 221.20 s with the graph and 218.63 s with eager execution. All 16 losses, final optimizer and adapter state, RNG and development outputs matched. These rates include the data copy and optimizer update. The graph harness reports its own warmup and capture protocol separately. [Trainer comparison](kernel-audit/grouped-scale/trainer-graph.json) · [Step timings including capture](kernel-audit/grouped-scale/sustained-steps.json)

## Inference, quality and remaining costs

The live round-one adapter and the round-three standalone checkpoint each matched all 1,800,522 compared logits over prefill and eight cached positions. For batch one, 512 prompt tokens and 32 new tokens, three alternating trials per setting gave median prefill 541.5 → 544.5 tokens/s, decode 3.172 → 3.217 tokens/s and request time 10.73 → 10.57 s. The head-clip replacement runs only during gradient-recording training. The original 128-update rounds remain the held-out evidence for the learned checkpoint, with test loss 1.97408 before training, 1.75759 after the third merge and 1.90349 for the official release. On the eight prompts, the selected checkpoint answered four correctly and the release answered five. [Live adapter parity](kernel-audit/grouped-scale/parity.json) · [Standalone decode](kernel-audit/grouped-scale/decode.json) · [Three-round quality and inference grid](RESULTS.md)

The selected instrumented update spent 4.008 s in the backbone forward, 0.178 s in head and loss forward, 5.325 s in backward and 0.051 s in AdamW. The five largest backward-node totals were GroupedBaseBackward 0.596 s, TiledProjectionBackward 0.548 s, ResidualAttentionBackward 0.413 s, ToCopyBackward0 0.354 s, MulBackward0 0.336 s. These are inclusive stream intervals from a separate profiled update. The two 2,304 × 2,304 routed projection directions accounted for 0.530 s across 96 calls. All native projection wrappers together accounted for 1.125 s in the traced update. That total is smaller than the remaining 2.97 s gap. Reaching the target requires savings in other parts of the training path as well. [Timing by projection shape and direction](kernel-audit/grouped-scale/shape-profile.json). Further work should measure TMA scale loads and matrix multiplication separately on the real expert histogram and reduce score, relative bias and value traffic in sliding attention. Native projection tracing establishes dispatch. Hardware counters for achieved bandwidth, occupancy and the fraction of theoretical FP4 peak remain unavailable. [Update components](kernel-audit/grouped-scale/update-components.json) · [Backward attribution](kernel-audit/grouped-scale/backward-nodes.json) · [Native launch trace](kernel-audit/grouped-scale/trace.json) · [Native wrapper totals](kernel-audit/grouped-scale/native.json)

## Where related work applies

NVIDIA's GEMM profiling tutorial times each precision at the actual projection dimensions and separates quantization costs. Apply that method to the 2,304-wide expert calls using the recorded routing histogram. Compare the full producer and consumer time, including quantization, scale movement and adapter work. Transformer Engine's full pretraining recipe includes two-dimensional weight scaling and gradient quantization with stochastic rounding. Adopting either here would change the numerical experiment and requires a new quality comparison. [GEMM profiling tutorial](https://docs.nvidia.com/deeplearning/transformer-engine/examples/gemm_profiling/gemm_profiling.html) · [Transformer Engine NVFP4](https://docs.nvidia.com/deeplearning/transformer-engine-releases/release-2.19/features/low_precision_training/nvfp4/nvfp4.html)

FlashAttention tiles attention to reduce memory traffic. Inkling's sliding-attention path still writes the score and probability matrices. A tiled implementation must accept a learned per-query sink, propagate gradients to the input-conditioned relative bias and preserve the intermediate BF16 rounding used for parity. FlexAttention's trainable score modifications offer a prototype for those gradients. Start with the captured layer-zero inputs and compare the forward output and all five gradients before running the full trainer. The earlier memory-efficient SDPA trial was 1.54× faster for that attention core and changed all five gradients. [FlashAttention](https://arxiv.org/abs/2205.14135) · [FlexAttention trainable biases](https://pytorch.org/blog/flexattention-for-inference/) · [Measured attention alternatives](ROUTING.md)

## Reproduction

Use the [pinned model, tokenizer, runtime and data](../../INKLING.md). Build on N1X with `bash build.sh` and `INKLING_BUILD_GROUPED_VARIANTS=1 bash build_cutlass.sh`. The following commands use new local output directories, the initial packed model (BASE), round-one adapters (ADAPTERS), round-three checkpoint (FINAL) and pinned data (DATA).

```bash
bench() {
  python inkling_train.py bench --model "$BASE" --data "$DATA" --out "$OUT/$1" \
    --microbatch 4 --loss-chunk-rows 256 --steps 16 --verify-bench-state --bench-dev "${@:2}"
}
source results/inkling/kernel-audit/expert-wgrad/selected.env
export INKLING_HEAD_CLIP=0 INKLING_FIXED_TILES=0 INKLING_DIRECT_SCALES=0
bench control
source results/inkling/kernel-audit/grouped-scale/selected.env
bench selected
bench graph --cuda-graph
python inkling_timings.py training "$OUT/control" "$OUT/selected" --verify-replay --out "$OUT/comparison.json"
python inkling_timings.py training "$OUT/selected" "$OUT/graph" --verify-replay --out "$OUT/graph-comparison.json"
python inkling_scale_probe.py --out "$OUT/packing.json"
python inkling_scale_probe.py --head-clip --out "$OUT/head-clipping.json"
INKLING_FIXED_TILES=1 python inkling_update_graph.py --model "$BASE" --data "$DATA" --out "$OUT/graph-harness.json" --steps 16 --checkpoint-regions none --reference "$OUT/selected"
python inkling_decode_compare.py --feature scale-recipe --model "$BASE" --adapters "$ADAPTERS" --data "$DATA" --parity-only --out "$OUT/parity.json"
python inkling_decode_compare.py --feature scale-recipe --model "$FINAL" --data "$DATA" --prompt-tokens 512 --new-tokens 32 --repeats 3 --out "$OUT/decode.json"
```

[Selected environment](kernel-audit/grouped-scale/selected.env) · [CUDA binary hashes and resources](kernel-audit/grouped-scale/native-build.txt) · [GPU regressions](kernel-audit/grouped-scale/regression.txt) · [Fresh-process resume](kernel-audit/grouped-scale/resume.json) · [Inkling and Granite compatibility](kernel-audit/grouped-scale/compatibility.json)

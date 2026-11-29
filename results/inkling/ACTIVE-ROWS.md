# Fixed-three-pass Inkling on N1X: active expert rows

The model has native FP4 instructions for the packed base products. Training also runs BF16 adapters and higher-precision routing, reductions and optimizer operations. Native instruction coverage alone cannot establish peak utilization. The timing bottleneck moved as we changed the implementation. The fixed target of 315.15 predicted tokens/s is five times the previously published native rate of 63.03. It requires a 2,048-position optimizer update in 6.50 seconds.

## Training on the actual machine

Every replay started with the same untrained packed checkpoint, optimizer settings, rank-16 adapters, seed and five batches of 2,048 predicted positions. The throughput is the total positions divided by elapsed wall time across updates 3–5. Update 1 includes lazy initialization. Update 2 is instrumented. The first four entries below use microbatch four and checkpoint every layer. The last control repeated the first control, with identical final adapter/optimizer and RNG hashes. The control rates demonstrate how far throughput moved over this session. [Per-update logs, workload, memory, development and state hashes](kernel-audit/active-rows/training.json)

| Implementation | Predicted tokens/s | Peak allocated GiB | Fifth update loss |
| --- | ---: | ---: | ---: |
| Existing native control | 66.70 | 42.83 | 2.29494 |
| Grouped FP4, PyTorch grouped adapters | 80.57 | 44.10 | 2.29494 |
| Grouped FP4 plus fused SwiGLU | 85.23 | 44.10 | 2.29913 |
| Grouped FP4 plus segmented Triton adapters, eager SwiGLU | 65.59 | 44.10 | 2.29768 |
| Existing native control following the segmented run | 35.86 | 42.83 | 2.29494 |

Grouped FP4 improved the first comparison by 1.21×. The segmented experiment ran 1.83× faster than the following control. The two comparisons used different time windows. Running grouped FP4 and fused SwiGLU with microbatch two and no layer checkpointing produced 83.43 tokens/s at 67.98 GiB. With four sequences, the first forward reached the vocabulary softcap and failed a 1.53 GiB allocation under the 84 GiB cap. A microbatch-one run without checkpointing or activation fusion achieved 55.08 tokens/s. Microbatch changes also affect gradient accumulation.

## Where the time goes

A subsequent per-node backward trace located the relative-position gather cost. A dedicated inverse lookup reproduced the five-update training state and raised the tiled-adapter control from 61.43 to 80.86 predicted tokens/s. [Backward kernels and checkpoint experiments](BACKWARD.md)

A synchronized 2,048-position grouped update spent 6.22 s in forward, 19.40 s in backward including recomputation, 37 ms in cross-entropy and 28 ms in the optimizer. Experts consumed 3.86 s of forward and 3.92 s during checkpoint recomputation. Sliding attention consumed 0.77 s of forward, block attention residuals 0.43 s and message gating 0.36 s. The module intervals are inclusive. The cross-entropy timing excludes the vocabulary head and its softcap. These event measurements do not provide hardware occupancy or achieved FP4 FLOP/s. [Full-update CUDA event breakdown](kernel-audit/active-rows/components.json)

We captured the first visit to physical layer 11 on four real training sequences. Its gate/up projection handled 16,384 routed assignments. A second, same-process test measured each backend on the same rows, generated upstream gradient and nonzero adapter weights. Intervals include both adapter products where applicable. Five measured CUDA event intervals followed a warmup for each operation. [All samples, route counts and shapes](kernel-audit/active-rows/real-adapter.json)

| Operation | PyTorch grouped | Segmented Triton |
| --- | ---: | ---: |
| Gate/up adapter forward | 52.12 ms | 1.31 ms |
| Gate/up adapter forward and all gradients | 114.16 ms | 4.75 ms |
| Both expert projections, activation, routing and all gradients | 311.65 ms | 118.21 ms |

In that same capture the packed gate/up base forward took 6.87 ms, its input gradient 6.83 ms, and token packing alone 0.53 ms. Segmentation cut the complete expert time by 2.64×. Further base GEMM tile tuning has less leverage on this shape than the remaining routed operations and recomputation.

Counting two operations per multiply-add on the 16,384 useful 2304×2304 assignments gives 25.34 TFLOP/s for that base forward, including packing and dispatch. The compiled grouped binary contains the SM121a block-scaled E2M1 tensor instruction. Actual issued instructions, tile padding and memory traffic require hardware counters. [Grouped binary disassembly](kernel-audit/active-rows/grouped-sass.txt)

The FP4 base and the BF16 adapter dispatch differently. The pinned PyTorch 2.11 CUDA grouped-BF16 operator gates its fast implementation by device architecture. Its fallback copies offsets to the CPU and dispatches a matrix product for each group. Thus keeping offsets on device in the FP4 wrapper alone does not make a live-adapter training step free of host synchronization. The Triton experiment removes this adapter overhead at a measurable numerical cost. [Pinned PyTorch dispatcher](https://github.com/pytorch/pytorch/blob/v2.11.0/aten/src/ATen/native/cuda/GroupedBlas.cpp#L623-L642) · [Pinned fallback implementation](https://github.com/pytorch/pytorch/blob/v2.11.0/aten/src/ATen/native/GroupedMMUtils.h#L113-L142)

Tracing now carries the event collector into checkpoint recomputation. One instrumented update on the PyTorch-adapter path took 44.01 s. It recorded 866 other native CUTLASS products and 288 grouped expert products, including 192 initial or recomputed forward products and 96 input-gradient products. The wrapper intervals summed to 1.50 s, or 3.4% of the update duration. They include GEMM dispatch and scale-layout work. Activation packing before entry, post-GEMM row scaling, adapters, routing and other model operations are outside these intervals. This is a time accounting for this configuration. The grouped wrappers processed 37.57 trillion logical matrix operations at 32.50 effective TFLOP/s across those intervals. [Trace summary](kernel-audit/active-rows/training-native-summary.json) · [All timed calls](kernel-audit/active-rows/training-trace.json.gz)

Eliminating the entire 1.50 s of measured native wrapper time from this 44.01 s update, with all other costs fixed, would yield about 1.035×. End-to-end gains beyond that require removing work outside those intervals. The four-expert BF16 dispatch probe on the installed runtime recorded one ATen copy, four scalar reads and four separate matrix multiplications for a single grouped call. [Local dispatch trace](kernel-audit/active-rows/grouped-dispatch.json)

## Correctness and quality

The grouped base with standard PyTorch adapters had the same loss as the padded control on the first 2,048 positions. Comparing all 406,142,976 BF16 adapter gradients before the optimizer step found 1,316 unequal elements, all in the gate/up LoRA B tensor of shared physical layer 6. The maximum absolute difference was 1.86 × 10⁻⁹. This locates the first observed training-state difference even though the post-update development metrics agreed through step five. [Every differing tensor](kernel-audit/active-rows/first-gradient.json) · [Full-update comparison code](../../inkling_gradient_compare.py)

A 128-row batched cuBLAS LoRA layout keeps sorted assignments on device and shares the tile map between the up and down expert projections. It matched the grouped PyTorch reference at all 1,800,522 sampled logits with trained round-one adapters. On the layer-11 histogram with generated activations and trained adapter weights, adapter forward and all gradients took 28.67 ms versus 112.74 ms with grouped PyTorch. The activation output was exact, and the input-gradient relative L2 was 2.7 × 10⁻⁸. The two weight-gradient errors were 0.00316 and 0.00318 because contributions from separate tiles are accumulated after each tile's BF16 weight-gradient product. A 32-row tile increased both errors. The same fixed-weight probe also isolated the two fusion switches. Fused SwiGLU alone gave 0.198 relative logit L2 and matched seven of nine top-token choices. Fused routing reduction alone gave 0.198 and matched nine of nine. [Layout and isolated fusion measurements](kernel-audit/active-rows/adapter-layouts.json)

The grouped base computes BF16 output from packed FP4 operands in forward and from the existing requantized transpose in backward. Device-produced descriptors and offsets support empty experts and keep routing counts off the host. Three projection cases reproduced the padded forward, input gradient and both adapter gradients exactly, including a 2304×2304 case. On the full model the grouped replay matched the fifth-update loss but diverged in its optimizer hash. The segmented adapter kernel accumulates in FP32 and writes BF16. The largest relative L2 difference across the tested isolated outputs and gradients was 0.000325. A fresh-process resume test on the reduced-width three-pass fixture reproduced 288 adapter tensors, optimizer state and RNG exactly. [Projection tests](kernel-audit/active-rows/grouped-smoke.json) · [Segmented tests](kernel-audit/active-rows/segmented-test.json) · [Resume verification](kernel-audit/active-rows/grouped-resume.json)

After five updates, the existing control scored 1.923834 nats/token on development and the segmented run scored 1.925073. The paired difference over 30 documents and 15,360 predicted positions was +0.001239, with a 95% paired bootstrap interval of [−0.004693, +0.007116]. Both scored 5/8 prompts. The sampled vocabulary logits had a relative L2 difference of 0.1102. These results leave the experimental training trajectory distinguishable and the direction of the development loss difference unresolved. The previously selected round-three checkpoint and its held-out score belong to the earlier training implementation. [Quality comparison](kernel-audit/active-rows/training.json) · [Selected model results](RESULTS.md)

**The adapter implementation changes model outputs at fixed weights.** On the untrained packed base with identical trained round-one adapters loaded, the grouped FP4 path with PyTorch adapter products matched every sampled logit on a 512-token prompt and eight subsequent cached positions. Replacing the adapter products with Triton changed two of nine top-token choices and gave 0.195 relative L2 across the sampled logits. With both activation and routing fusion also enabled the relative L2 was 0.217. These experiments stay opt-in. The development scores above include both the training trajectory and the backend used to score it. [Same-adapter measurements](kernel-audit/active-rows/same-live-state.json)

## Memory, recomputation and inference

**For the next training experiment, use tiled LoRA with FP32 weight-gradient accumulation.** Across updates 3–5 it sustained 61.30 predicted tokens/s at 44.09 GiB, compared with 61.19 for BF16 tile partials and 46.85 for ordinary grouped adapters in this measurement window. On 30 development documents it scored 1.922669 versus 1.923834 for the control. The paired difference was −0.001164 nats/token, with 95% interval [−0.005656, +0.003545]. Prompt scores were 6/8 and 5/8, respectively. Five updates provide no evidence of a broader quality gain. The optimizer trajectory differs and the existing three-round selected model was trained using the original implementation. [Matched timing and quality](kernel-audit/active-rows/training.json)

The tiled BMM implementation ran at 61.19 predicted tokens/s versus 46.85 for the preceding standard grouped-adapter control, a 1.31× end-to-end improvement at 44.10 GiB for both. After five updates it scored 1.925381 versus 1.923834 development nats/token. The paired difference was +0.001547 [−0.004089, +0.007373]. It scored 6/8 versus 5/8 prompts. Its post-training sampled logits differed by 0.109 relative L2 even though the implementation reproduced all sampled logits at fixed weights. Keep the tiled adapter opt-in for training. Whole-device sampling over the candidate process gave median 2,512 MHz and 63 °C. Utilization reported by the driver includes other device work and does not measure tensor-core occupancy. [Five-update comparisons](kernel-audit/active-rows/training.json) · [Fixed-weight replay](kernel-audit/active-rows/tiled-live-parity.json) · [Device telemetry](kernel-audit/active-rows/tiled-device.json)

Reusing frozen decoded controls for one whole update ran at 46.87 predicted tokens/s versus 46.85 in the immediately following uncached run. Peak allocations were 44.23 and 44.10 GiB. The fifth-update adapter, optimizer and RNG hashes matched between the runs. Both matched the padded control on every development document loss, all eight prompt choices and the sampled logits. The control cache stays disabled by default. [Matched training and development records](kernel-audit/active-rows/training.json)

Checkpointing alternate physical layers gave 56.03 tokens/s with PyTorch grouped adapters and fused SwiGLU. Enabling segmented adapters gave 80.36 tokens/s. Fusing the routing-weight multiplication, inverse permutation and reduction raised this to 84.83 tokens/s and reduced peak allocation from 73.74 to 72.06 GiB. Development loss for that last run was 1.926361, with a paired difference from the existing control of +0.002527 [−0.002784, +0.007976]. The segmented run before routing fusion had a larger paired difference of +0.004820 [+0.000617, +0.009159]. A 256-row vocabulary loss allowed the fully uncheckpointed configuration to finish its first update, but the next forward exhausted the allocator budget inside a loop message gate. [Runs, peaks and allocation failures](kernel-audit/active-rows/training.json)

On the combined experimental backend, another full-update profile measured 5.42 s in forward and 18.64 s in backward including recomputation. Sliding attention and experts each accounted for about 1.38 s of forward. Message gating accounted for 0.70 s and block attention residuals 0.64 s. Optimizing the expert alone can no longer close the 6.50 s whole-update target. Capture the complete update again after changing attention, residuals or checkpoint boundaries. [Optimized update profile](kernel-audit/active-rows/optimized-update.json)

On the standalone round-three checkpoint, the grouped FP4 path reproduced all 1,800,522 sampled logits in the same short cached test. Three alternating trials per backend with a 512-token prompt and 16 generated tokens reduced median time to first token from 4.23 to 1.39 s and request latency from 8.74 to 5.97 s. Median decode was 3.33 and 3.27 tokens/s respectively. Both paths used the existing indexed kernel for individual generated tokens. [Inference checks and measurements](kernel-audit/active-rows/short-inference.json)

The full 128-token generation workload used three alternating measurements per implementation and shape. Each pair used the same model in the same process. Sampled logits at the end of prefill and eight subsequent cached positions matched exactly in all four shapes, including 2,048-token prompts. Decode rates moved by −1.3% to +0.5%. The largest absolute improvement was 17.30 seconds per batch of two requests with 2,048-token prompts. [All 24 timed requests and correctness checks](kernel-audit/active-rows/inference.json)

| Batch × prompt | Padded TTFT | Grouped TTFT | Padded request | Grouped request |
| --- | ---: | ---: | ---: | ---: |
| 1 × 512 | 4.24 s | 1.37 s | 43.34 s | 40.38 s |
| 1 × 2,048 | 17.17 s | 7.30 s | 56.55 s | 46.38 s |
| 2 × 512 | 7.40 s | 2.49 s | 56.68 s | 51.63 s |
| 2 × 2,048 | 32.39 s | 14.50 s | 83.02 s | 65.72 s |

## Infrastructure priorities and related work

1. **Shorten expert backward while preserving the trained model.** Fusing inverse permutation with top-k weighting and reduction reduced peak memory, but changed fixed-weight logits. Tiled BMM preserves the sampled forward outputs. With the same routing histogram and generated BF16 inputs and weights, keeping tile weight-gradient products and their cross-tile sum in FP32 until the final BF16 write reduced the two relative L2 errors from 0.00317 to 0.0000137 and 0.0000170. Forward and backward took 32.94 ms versus 28.41 ms with BF16 partials and 109.32 ms with ordinary grouped PyTorch. Punica and vLLM describe segmented serving and MoE-specific layouts. Training additionally needs input, adapter-weight and routing-weight gradients. LoRAFusion identifies repeated activation reads as a training cost. [Precision probe](kernel-audit/active-rows/tile-fp32-grad.json) · [Punica](https://github.com/punica-ai/punica) · [vLLM MoE LoRA](https://vllm.ai/blog/2026-02-26-multi-lora) · [LoRAFusion](https://arxiv.org/abs/2510.00206)
2. **Spend memory where it saves recomputation.** The full model repeats shared physical layers 6–17. Selective checkpointing retains activations for a subset of physical layers while keeping every logical pass and every adapter gradient. Time the entire update at each allocation level. A sequence-chunked head/loss can reduce peak vocabulary storage while reusing the existing FP4 projection and its quantized input-gradient rule. Apple’s Cut Cross-Entropy motivates this approach. Its dense linear interface would require a different integration for these packed masters. [Cut Cross-Entropy](https://github.com/apple-aiml-research/ml-cross-entropy)
3. **Profile the remaining forward and backward separately.** Keep the indexed single-token decode path. Use the real expert histogram when testing tile sizes or workspace reuse. For sliding attention, preserve sink normalization, position bias and the window. For a short-convolution replacement, verify both full sequences and incremental state. Compare checkpoint I/O on one filesystem and include merge, verification and cold load in round wall time. On the selected checkpoint, the earlier cold-hinted load was 9.17 s and the warm load 7.21 s. These are separate from training throughput. [CUTLASS 79d](https://github.com/NVIDIA/cutlass/blob/v4.3.5/examples/79_blackwell_geforce_gemm/79d_blackwell_geforce_nvfp4_grouped_gemm.cu) · [Original implementation audit](KERNEL-AUDIT.md) · [Round and I/O timings](RESULTS.md)

### Attention and checkpoint policy

The pinned Inkling attention code computes a learned position bias and an extra sink logit per query, applies FP32 softmax, then casts the probabilities to the query dtype before the value product. Its model class disables the generic accelerated attention integrations. A candidate kernel must propagate gradients through the query-dependent sink and position bias, and preserve the window at the cache boundary. FlexAttention's block masks and score modification offer an implementation route. First compare the output, input gradients and both bias gradients at the real head sizes before testing the full model. [FlexAttention paper](https://proceedings.mlsys.org/paper_files/paper/2025/file/61a9278dfef5f871b5e472389f8d6fa1-Paper-Conference.pdf) · [Transformers sink normalization implementation](https://github.com/huggingface/transformers/blob/main/src/transformers/integrations/flex_attention.py)

The alternate-layer checkpoint experiment suggests a finer-grained trial. Retain a costly operator's output only when its measured recomputation time justifies its peak live bytes in the three-pass graph. The direct ctypes CUDA launches need explicit handling because an ATen-only checkpoint policy cannot see inside them. Compare complete updates within the 84 GiB allocation budget. Alternate control and candidate runs and collect device clocks alongside each trial, given the observed variation between identical controls. [PyTorch selective activation checkpointing](https://pytorch.org/blog/activation-checkpointing-techniques/)

## Reproduction

Both tiled variants reproduced all 1,800,522 sampled logits with the same trained adapters. In separate fresh-process resume tests on the reduced-width, fixed-three-pass model, both reproduced all 288 adapter tensors and the optimizer and RNG state. The nine regression tests passed on the N1X. [FP32-partial fixed-weight check](kernel-audit/active-rows/tiled-fp32-live-parity.json) · [BF16-partial resume](kernel-audit/active-rows/tiled-resume.json) · [FP32-partial resume](kernel-audit/active-rows/tiled-fp32-resume.json) · [Regression results](kernel-audit/active-rows/kernel-tests.txt)

Use the pinned environment in [the Inkling instructions](../../INKLING.md), CUTLASS v4.3.5, CUDA 12.9, and Triton 3.6.0 for the segmented adapter. Build both CUDA libraries and the grouped extension. Use independent output directories and keep weights and tokenized data local.

```bash
set -e
bash build.sh
bash build_cutlass.sh
export NVFP4_BACKEND=hybrid CUBLAS_WORKSPACE_CONFIG=:4096:8
export INKLING_CUDA_BUDGET_GIB=84 INKLING_COMPACT_EXPERT_ACTIVATION=1 INKLING_FUSED_ROW_SCALE=1
python -m unittest test_inkling_grouped test_inkling_benchmark
python inkling_gradient_compare.py --model "$BASE" --data "$DATA" --out "$OUT/first-gradient.json"
INKLING_GROUPED_EXPERTS=1 python inkling_routed_bench.py \
  --model "$BASE" --data "$DATA" --out "$OUT/real-adapter.json"
for variant in control grouped segmented; do
  grouped=0
  segmented=0
  if [[ $variant != control ]]; then grouped=1; fi
  if [[ $variant == segmented ]]; then segmented=1; fi
  INKLING_GROUPED_EXPERTS=$grouped INKLING_SEGMENTED_ADAPTER=$segmented \
    python inkling_train.py bench --model "$BASE" --data "$DATA" --out "$OUT/$variant" \
    --steps 5 --microbatch 4 --checkpointing --verify-bench-state --bench-dev
done
for partial in 1 fp32; do
  INKLING_GROUPED_EXPERTS=1 INKLING_TILED_ADAPTER=$partial python inkling_train.py bench \
    --model "$BASE" --data "$DATA" --out "$OUT/tiled-$partial" --steps 5 --microbatch 4 \
    --checkpointing --verify-bench-state --bench-dev
done
INKLING_GROUPED_EXPERTS=1 INKLING_SEGMENTED_ADAPTER=1 INKLING_FUSED_SWIGLU=1 INKLING_FUSED_COMBINE=1 \
  python inkling_profile.py update --model "$BASE" --data "$DATA" --out "$OUT/profile" --checkpoint-every 2
python inkling_decode_compare.py --feature grouped --parity-only --model "$BASE" \
  --adapters "$RUN/round-1/resume.pt" --data "$DATA" --out "$OUT/live-parity.json"
for batch in 1 2; do
  for length in 512 2048; do
    python inkling_decode_compare.py --feature grouped --model "$FINAL" --data "$DATA" \
      --batch "$batch" --prompt-tokens "$length" --new-tokens 128 --repeats 3 \
      --out "$OUT/inference-b$batch-p$length.json"
  done
done
```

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

A synchronized 2,048-position grouped update spent 6.22 s in forward, 19.40 s in backward including recomputation, 37 ms in cross-entropy and 28 ms in the optimizer. Experts consumed 3.86 s of forward and 3.92 s during checkpoint recomputation. Sliding attention consumed 0.77 s of forward, block attention residuals 0.43 s and message gating 0.36 s. The module intervals are inclusive. The cross-entropy timing excludes the vocabulary head and its softcap. These event measurements do not provide hardware occupancy or achieved FP4 FLOP/s. [Full-update CUDA event breakdown](kernel-audit/active-rows/components.json)

We captured the first visit to physical layer 11 on four real training sequences. Its gate/up projection handled 16,384 routed assignments. A second, same-process test measured each backend on the same rows, generated upstream gradient and nonzero adapter weights. Intervals include both adapter products where applicable. Five measured CUDA event intervals followed a warmup for each operation. [All samples, route counts and shapes](kernel-audit/active-rows/real-adapter.json)

| Operation | PyTorch grouped | Segmented Triton |
| --- | ---: | ---: |
| Gate/up adapter forward | 52.12 ms | 1.31 ms |
| Gate/up adapter forward and all gradients | 114.16 ms | 4.75 ms |
| Both expert projections, activation, routing and all gradients | 311.65 ms | 118.21 ms |

In that same capture the packed gate/up base forward took 6.87 ms, its input gradient 6.83 ms, and token packing alone 0.53 ms. Segmentation cut the complete expert time by 2.64×. Further base GEMM tile tuning has less leverage on this shape than the remaining routed operations and recomputation.

## Correctness and quality

The grouped base computes BF16 output from packed FP4 operands in forward and from the existing requantized transpose in backward. Device-produced descriptors and offsets support empty experts and keep routing counts off the host. Three projection cases reproduced the padded forward, input gradient and both adapter gradients exactly, including a 2304×2304 case. On the full model the grouped replay matched the fifth-update loss but diverged in its optimizer hash. The segmented adapter kernel accumulates in FP32 and writes BF16. The largest relative L2 difference across the tested isolated outputs and gradients was 0.000325. A fresh-process resume test on the reduced-width three-pass fixture reproduced 288 adapter tensors, optimizer state and RNG exactly. [Projection tests](kernel-audit/active-rows/grouped-smoke.json) · [Segmented tests](kernel-audit/active-rows/segmented-test.json) · [Resume verification](kernel-audit/active-rows/grouped-resume.json)

After five updates, the existing control scored 1.923834 nats/token on development and the segmented run scored 1.925073. The paired difference over 30 documents and 15,360 predicted positions was +0.001239, with a 95% paired bootstrap interval of [−0.004693, +0.007116]. Both scored 5/8 prompts. The sampled vocabulary logits had a relative L2 difference of 0.1102. These results leave the experimental training trajectory distinguishable and the direction of the development loss difference unresolved. The previously selected round-three checkpoint and its held-out score belong to the earlier training implementation. [Quality comparison](kernel-audit/active-rows/training.json) · [Selected model results](RESULTS.md)

## Infrastructure priorities and related work

1. **Shorten expert backward and avoid saving full FP32 routing tensors.** The new segmented kernel handles both low-rank directions and the two adapter weight gradients, including zero gradients for empty experts. The next comparison fuses inverse permutation with top-k weighting and reduction and reuses sorted BF16 values in backward. Punica and vLLM show segmented serving and MoE-specific shrink/expand layouts. Training also needs the input, weight and routing-weight gradients. LoRAFusion identifies repeated activation reads as a training cost and provides a useful fusion comparison. [Punica](https://github.com/punica-ai/punica) · [vLLM MoE LoRA](https://vllm.ai/blog/2026-02-26-multi-lora) · [LoRAFusion](https://arxiv.org/abs/2510.00206)
2. **Spend memory where it saves recomputation.** The full model repeats shared physical layers 6–17. Selective checkpointing retains activations for a subset of physical layers while keeping every logical pass and every adapter gradient. Time the entire update at each allocation level. A sequence-chunked head/loss can reduce peak vocabulary storage while reusing the existing FP4 projection and its quantized input-gradient rule. Apple’s Cut Cross-Entropy motivates this approach. Its dense linear interface would require a different integration for these packed masters. [Cut Cross-Entropy](https://github.com/apple-aiml-research/ml-cross-entropy)
3. **Profile the remaining forward and backward separately.** Keep the indexed single-token decode path. Use the real expert histogram when testing tile sizes or workspace reuse. For sliding attention, preserve sink normalization, position bias and the window. For a short-convolution replacement, verify both full sequences and incremental state. Compare checkpoint I/O on one filesystem and include merge, verification and cold load in round wall time. On the selected checkpoint, the earlier cold-hinted load was 9.17 s and the warm load 7.21 s. These are separate from training throughput. [CUTLASS 79d](https://github.com/NVIDIA/cutlass/blob/v4.3.5/examples/79_blackwell_geforce_gemm/79d_blackwell_geforce_nvfp4_grouped_gemm.cu) · [Original implementation audit](KERNEL-AUDIT.md) · [Round and I/O timings](RESULTS.md)

## Reproduction

Use the pinned environment in [the Inkling instructions](../../INKLING.md), CUTLASS v4.3.5, CUDA 12.9, and Triton 3.6.0 for the segmented adapter. Build both CUDA libraries and the grouped extension. Use independent output directories and keep weights and tokenized data local.

```bash
set -e
bash build.sh
bash build_cutlass.sh
export NVFP4_BACKEND=hybrid CUBLAS_WORKSPACE_CONFIG=:4096:8
export INKLING_CUDA_BUDGET_GIB=84 INKLING_COMPACT_EXPERT_ACTIVATION=1 INKLING_FUSED_ROW_SCALE=1
python -m unittest test_inkling_grouped test_inkling_benchmark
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
```

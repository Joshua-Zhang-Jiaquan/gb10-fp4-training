# Training-step profile and activation storage on RTX Spark N1X

The 5× target is 315.15 predicted tokens/s, or 6.50 seconds per 2,048-target optimizer update. The reference is 63.03 tokens/s. The full-width experiments below use the same three model passes, rank-16 adapters, alpha 32, batch of four 512-token sequences, packed NVFP4 masters and deterministic data order. The full-model trials start from the untrained packed checkpoint. The separate cached-logit comparison loads trained round-one adapters.

The fastest parity-preserving replay used scalar lookup for capped SwiGLU, compact LoRA, checkpointing of message gates and residual mixers, a 256-row chunked loss and native transpose construction. It reached **111.61 tokens/s** at **70.99 GiB**. Its three timed updates took 18.33, 18.34 and 18.37 s. All five losses and the final adapter, optimizer and CUDA RNG hashes matched the fresh 92.46 tokens/s control. This is **1.77×** the 63.03 reference. Reaching the target still requires **2.82×** the measured throughput. The alternate policy checkpointing every third physical layer reached 106.61 tokens/s at 71.84 GiB with the same state. [Full training comparisons](kernel-audit/elementwise/training.json)

Both policies reproduced every development document loss, sampled logit and scored prompt record. Development loss was **1.922669 nats/token** on 15,360 targets across 30 documents, with **6/8** prompts correct. In a reduced-width three-pass fixture, each policy reproduced the next update in a fresh process across all 288 adapter tensors, optimizer state and RNG. The 16 regression tests passed on the local GPU. These results cover the five-update replay and the restart fixture. [Mixer resume](kernel-audit/elementwise/mixer-resume.json) · [Stride-three resume](kernel-audit/elementwise/scalar-resume.json) · [Regression tests](kernel-audit/elementwise/kernel-tests.txt)

## Where time goes

In a warmed control update the backbone forward took 7.03 s, the chunked vocabulary head and loss took 0.23 s, backward took 15.08 s, and AdamW took 0.05 s. The forward backbone alone exceeds the target time for the entire update. Forward intervals included 3.37 s in routed experts, 1.30 s in sliding attention, 0.67 s in inter-pass message gates and 0.63 s in block residual mixing. Within the expert interval, capped SwiGLU took 0.79 s. Backward replayed another 1.70 s of expert forward calls, including 0.43 s of SwiGLU. These parent and child intervals overlap. [CUDA stream measurements](kernel-audit/elementwise/half-profile.json)

In a separate 22.43 s traced control update, the 736 regular CUTLASS, 240 grouped CUTLASS and eight wide projection wrapper calls totaled 1.36 s. The wrappers include scale layout and dispatch where applicable. Activation quantization and post-GEMM row scaling run outside those intervals. Speeding up only the instructions inside those wrappers cannot cover the 15.93 s gap to the target in that update. CUPTI hardware timestamps were unavailable on this WSL stack. [Native wrapper measurements](kernel-audit/elementwise/native-wrappers.json)

The published full rounds spent 103–192 s merging and 28–33 s saving the packed master. Round 3 spent about 1.6% of its 225-minute wall time on those two operations. Faster checkpoint I/O would improve turnaround, but cannot explain the step-time gap. The five-update benchmark excludes merge, save and quality evaluation from measured update latency. [Full-round infrastructure timings](full/round-timings.json)

A second instrumented update recorded 984 activation-packing calls in 0.320 s and 984 post-product row-scaling calls in 0.327 s. The 144 tiled adapter forward calls, including replay, took 1.420 s, and their 192 weight-gradient calls took another 0.749 s. The 240 grouped base products took 1.454 s inclusive of their packing and scaling. These figures put a ceiling on the return from tuning the activation packer alone. [Projection phase measurements](kernel-audit/elementwise/projection-phases.json)

## Kernel changes

- **Capped SwiGLU.** Each BF16 input has one of 65,536 bit patterns. PyTorch evaluates the scalar softcaps and sigmoid once per input pattern on the active GPU. A Triton kernel indexes those FP32 tables, preserves the two multiplications and rounds once to BF16. Backward retains the original pair of BF16 values and retrieves the derivative factors by index. The lookup tables occupy 1.5 MiB per pair of caps. The round-one fixed-weight comparison reproduced all 1,800,522 logits at one prefill and eight cached positions. [Lookup implementation](../../inkling_swiglu_lut.py) · [Fixed-weight result](kernel-audit/elementwise/lookup-parity.json)
- **RMS normalization.** The fused row reduction stores a single FP32 inverse RMS per row. The different order of FP32 reduction reached 99.61 tokens/s versus 92.46 for the fresh control, but changed top-token predictions and raised five-update development loss from 1.922669 to 1.927988. The paired 95% document-bootstrap interval for the increase was +0.00055 to +0.00980 nats/token. The fixed-weight relative logit L2 was 0.1955. Keep this option disabled for parity-sensitive training. [RMS implementation](../../inkling_rms.py) · [Fixed-weight result](kernel-audit/elementwise/rms-parity.json) · [Training and development comparisons](kernel-audit/elementwise/training.json)
- **Expert LoRA storage.** The compact tiled implementation saves the active input rows, original adapter weights, tile map and rank-sized intermediate. It recreates zero-padded inputs and selected tile weights during backward. The two BF16 products and the FP32 per-expert gradient reductions retain the original shapes and order. [Tiled adapter implementation](../../inkling_grouped.py)

## Gradient and memory checks

The first lookup backward processed two values per Triton lane. On three samples of 1,179,648 gate/up pairs, its outputs matched eager exactly but 2, 524 and 100 gate gradients differed after BF16 rounding. The discrepancies included gate value −1.21875, where the two terms of the gradient nearly cancel. All up gradients matched. Keeping one value per lane with four warps and 128 values per block removed all observed discrepancies on those same samples. Replaying the original PyTorch expression in backward also removed them. The isolated sample does not establish full-training parity. [Rounding examples](kernel-audit/elementwise/activation-rounding.json) · [Same-input launch geometry sweep](kernel-audit/elementwise/lookup-launch.json)

At checkpoint stride two, the vector lookup reached 102.62 tokens/s and 70.05 GiB, compared with 92.46 tokens/s and 78.49 GiB for eager. Development loss increased by 0.00128 nats/token, with a paired 95% interval of −0.00354 to +0.00584. Using the lookup forward and PyTorch backward reached 93.44 tokens/s at 70.06 GiB and matched the control's five losses, training-state hashes and all development outputs. The compact adapter with vector lookup at stride three reached 106.69 tokens/s and matched the vector lookup training trajectory. The no-layer-checkpoint runs exceeded the 84 GiB allocation cap. [Per-update and development evidence](kernel-audit/elementwise/training.json) · [Allocation failures](kernel-audit/elementwise/memory-limits.json)

Checkpointing just the message gates and residual mixers, retaining the expert and attention outputs, reached 100.48 tokens/s at 70.99 GiB with compact adapters and lookup forward plus PyTorch backward. The final training state matched, as did every development document, sampled logit and prompt score. Changing the checkpoint boundary can reduce recomputation without changing those results. [Matched five-update comparisons](kernel-audit/elementwise/training.json)

## Native FP4 transpose initialization

The previous backward path built its derived FP4 operand one expert and 128 columns at a time. A new CUDA kernel decodes each source element with its original scales, rounds it to BF16, then quantizes the transposed 16-value block in registers. Each physical projection launches once. The master on disk retains its original packed values. On the untrained checkpoint, all 14,382,240,768 transposed payload and scale bytes matched across all 193 projection modules. Creating those operands took **1.84 s versus 46.04 s**, a **25.0×** initialization speedup. The probe alternates the implementation order across physical modules and synchronizes each measurement. [Per-projection bytes and timings](kernel-audit/elementwise/transpose-parity.json) · [CUDA implementation](../../inkling_unpack.cu)

In fresh training processes, first-update time fell from 85.37 to 26.53 s. The steady-state rates were 92.46 and 92.35 tokens/s, consistent with paying the transpose cost once per loaded master. The five losses, final training state and development records matched. [Fresh-process update observations](kernel-audit/elementwise/training.json)

## Standalone inference

On the trained, adapter-free round-three checkpoint, three alternating batch-one requests per implementation used a 512-token prompt and 32 generated tokens. Lookup reduced median time to first token from 1.319 to 1.182 s, increasing prefill throughput from 388 to 433 tokens/s. Median end-to-end time was 11.31 versus 10.93 s, and all 1,800,522 sampled logits matched. Median decode rates were 3.10 and 3.19 tokens/s. Single-token decode uses the same indexed expert implementation in both runs, so these measurements establish an improvement in prefill. [Request measurements and parity](kernel-audit/elementwise/standalone-inference.json)

## Related implementations and implications

Transformer Engine uses 16×16 weight-scale tiles in its default NVFP4 recipe so rowwise and columnwise values agree. Inkling's imported expert weights have one scale per 16 values along a row. Reordering the packed nibbles alone would group values that had different scales. This is why the transpose kernel decodes and requantizes while preserving Inkling's existing backward operand byte for byte. [NVIDIA Transformer Engine NVFP4 layout](https://docs.nvidia.com/deeplearning/transformer-engine/features/low_precision_training/nvfp4/nvfp4.html)

NVIDIA's Megatron Core exposes an MoE activation recomputation boundary. Inkling's scalar table is a model-specific way to retain fewer activation bytes while avoiding another pair of projections. MegaBlocks shows why padding in a routed expert layer consumes both compute and memory. Here the native FP4 products already take active rows, while the tiled BF16 adapter pads for cuBLAS. These are distinct optimization opportunities. [Megatron activation recomputation](https://docs.nvidia.com/nemo/megatron-bridge/latest/training/activation-recomputation.html) · [MegaBlocks, MLSys 2023](https://proceedings.mlsys.org/paper_files/paper/2023/hash/5a54f79333768effe7e8927bcccffe40-Abstract-mlsys2023.html)

NVIDIA's block-scaled grouped GEMM tutorial distinguishes per-expert alignment of scale factors from the compact layout of active rows. PyTorch CUDA Graphs can remove repeated launch setup for fixed shapes and addresses. We tested this on physical expert layer 11 with trained round-one adapters, actual hidden states, and two routes with 16,384 assignments each. The busiest experts received 1,211 and 1,101 assignments. [CUTLASS block-scaled grouped GEMM](https://docs.nvidia.com/cutlass/latest/media/docs/operators/tutorials/010_moe_grouped_gemm.html) · [PyTorch graph capture constraints](https://docs.pytorch.org/docs/stable/notes/cuda.html#cuda-graphs)

The first graph capture failed on an event wait for previously prepared weight scales. Skipping the redundant wait when producer and consumer share the same stream allowed capture and replay. Both routes produced identical outputs and all six gradients. Eager versus graph medians were 166.21 vs 165.44 ms and 165.06 vs 161.28 ms. With a **1.005–1.023×** speedup on this expert, the next infrastructure priority is reducing intermediate memory traffic through the expert products and routing reduction. The bound applies to this single-layer experiment. Attention and residual execution deserve independent measurements. [Actual route counts, wall times and gradient checks](kernel-audit/elementwise/expert-graph.json)

## Reproduction

Build the native libraries in the [pinned ARM64 WSL environment](../../INKLING.md). Set `BASE` to the untrained packed checkpoint, `DATA` to the prepared data directory, and `OUT` to a fresh results directory. The two profile invocations instrument one warmed update. Training rates divide the 6,144 positions in updates 3–5 by their total synchronized wall time. The first update initializes the transpose cache and the second records a projection trace.

```bash
export NVFP4_BACKEND=hybrid CUBLAS_WORKSPACE_CONFIG=:4096:8 INKLING_CUDA_BUDGET_GIB=84
export INKLING_GROUPED_EXPERTS=1 INKLING_TILED_ADAPTER=fp32 INKLING_RELATIVE_BIAS=1 INKLING_SHORT_CONV_DX=1
export INKLING_COMPACT_EXPERT_ACTIVATION=1 INKLING_FUSED_ROW_SCALE=1
python -m unittest test_inkling_elementwise test_inkling_grouped test_inkling_backward test_inkling_benchmark
for option in 0 lookup lookup-replay; do
  INKLING_FUSED_SWIGLU=$option python inkling_train.py bench --model "$BASE" --data "$DATA" \
    --out "$OUT/activation-$option" --steps 5 --microbatch 4 --checkpointing --checkpoint-every 2 \
    --loss-chunk-rows 256 --verify-bench-state --bench-dev
done
for opt in "" "--projection-phases"; do
  python inkling_profile.py update --model "$BASE" --data "$DATA" --out "$OUT/profile$opt" \
    --checkpoint-every 2 --loss-chunk-rows 256 $opt
done
python inkling_decode_compare.py --feature lookup --parity-only --model "$BASE" \
  --adapters "$ROUND_ONE/resume.pt" --data "$DATA" --out "$OUT/lookup-parity.json"
python inkling_decode_compare.py --feature lookup-scalar --model "$ROUND_THREE/packed" \
  --data "$DATA" --new-tokens 32 --repeats 3 --out "$OUT/standalone-inference.json"
python inkling_transpose_probe.py --model "$BASE" --out "$OUT/transpose-parity.json"
python inkling_expert_graph.py --model "$BASE" --adapters "$ROUND_ONE/resume.pt" \
  --data "$DATA" --out "$OUT/expert-graph.json"
INKLING_TILED_ADAPTER=compact INKLING_FUSED_SWIGLU=lookup-replay python inkling_train.py bench \
  --model "$BASE" --data "$DATA" --out "$OUT/compact-mixers" --steps 5 --microbatch 4 \
  --checkpointing --checkpoint-regions mixers --loss-chunk-rows 256 --verify-bench-state --bench-dev
INKLING_NATIVE_TRANSPOSE=1 INKLING_TILED_ADAPTER=compact INKLING_FUSED_SWIGLU=lookup-scalar \
  python inkling_train.py bench --model "$BASE" --data "$DATA" --out "$OUT/scalar-mixers" \
  --steps 5 --microbatch 4 --checkpointing --checkpoint-regions mixers --loss-chunk-rows 256 \
  --verify-bench-state --bench-dev
INKLING_NATIVE_TRANSPOSE=1 INKLING_TILED_ADAPTER=compact INKLING_FUSED_SWIGLU=lookup-scalar \
  python inkling_train.py bench --model "$BASE" --data "$DATA" --out "$OUT/scalar-third" \
  --steps 5 --microbatch 4 --checkpointing --checkpoint-every 3 --loss-chunk-rows 256 \
  --verify-bench-state --bench-dev
```

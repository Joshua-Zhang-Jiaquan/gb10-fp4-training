# Backward kernels on RTX Spark N1X

The control uses grouped native NVFP4 expert products and tiled BF16 LoRA with FP32 accumulation for the weight gradients. Each optimizer update consumes four 512-token sequences with the original three passes and rank 16. Timings use the total 6,144 predicted positions in updates 3–5 divided by their synchronized wall time. Update 1 warms the process and update 2 records native calls.

## How the kernels were selected

In the second update of a warmed full-model run, the original forward graph contained 21,507 autograd nodes. CUDA events around node execution measured 7.89 seconds in 96 gather-gradient calls and 6.86 seconds in 176 convolution-gradient calls, within a 26.46-second instrumented backward pass. Each interval includes any checkpoint recomputation that its node triggers. The gather category includes both the router and the relative-position lookup. End-to-end comparisons below use independent runs without these node hooks. [Original backward profile](kernel-audit/backward/before-nodes.json)

Inkling constructs consecutive key positions. For a query at position `q`, a valid relative distance `d` has exactly one key at `q - d`. The new Triton operator uses this mapping in both directions, avoiding a general scatter reduction in backward. It retains the original position projection, bias bank, attention mask, softmax and learned sink. It reads the first distance for each query so cached decoding can use a shifted key range.

The four-tap static depthwise convolutions have frozen FP32 weights. Their input gradient needs at most four future output gradients at the same channel. A second opt-in operator uses this stencil and retains the reference forward convolution and residual. Cached calls, evaluation and dynamic-weight convolutions use the model's existing implementation.

## Full-model measurements

The relative-bias kernel raised complete training throughput from 61.43 to 80.86 predicted tokens/s (1.316×). All five losses, final adapter/optimizer and RNG hashes, all 30 development document losses, the sampled logits and all eight prompt records matched the control. Development loss was 1.922669 nats/token on 15,360 positions, with 6/8 prompts correct. Peak allocation was 44.10 GiB versus 44.09 GiB. Adding the four-tap convolution gradient yielded 80.79 tokens/s with the same state and quality. The evidence supports enabling the relative-bias kernel in this configuration. The convolution experiment adds no measurable throughput at the original checkpoint policy. [Training and quality records](kernel-audit/backward/training.json) · [Regression tests](kernel-audit/backward/kernel-tests.txt)

## Backward and cached replay

Checkpointing the MoE, message gates and residual mixers individually kept the attention activations available for backward. It reached **89.10 predicted tokens/s at 62.82 GiB**, 1.45× the fresh control. All five losses, final training-state hashes and the full development evaluation matched. The unchanged 5× target of 315.15 tokens/s requires 6.50 seconds per update. This run took about 23 seconds. [Per-update observations and comparisons](kernel-audit/backward/training.json)

With both kernels enabled, instrumented backward fell to 18.44 s. The 48 relative-bias input-gradient calls took 0.103 s and the 48 remaining gather-gradient calls took 0.059 s. The convolution-node total stayed at 6.85 s. A separate fixed-weight replay used the actual round-one adapters, a 2,048-token prompt and eight cached continuations. All 1,800,522 sampled logits matched across the two relative-bias implementations. [Updated backward profile](kernel-audit/backward/after-nodes.json) · [Cached replay](kernel-audit/backward/cached-relative.json)

An additional instrumented update measured the inside of each of the 176 custom convolution gradients. Accessing the saved tensor took 6.719 s in total. Allocating the gradient and launching the four-tap kernel then took 0.070 s. Under whole-layer checkpointing, requesting the saved tensor triggers layer recomputation. This explains why replacing the convolution arithmetic alone produced nearly identical full-update times. [Internal CUDA event measurements](kernel-audit/backward/conv-replay.json)

## Memory and vocabulary loss

Checkpointing every other physical layer completed one update, then exhausted the 84 GiB budget when the vocabulary softcap requested another 1.53 GiB. Computing the vocabulary loss in 256-position chunks allowed this policy to sustain **91.87 predicted tokens/s** at **78.49 GiB**. The final adapter/optimizer and RNG hashes matched the control. The region policy traded about 3% of that throughput for 15.67 GiB less peak memory. [Allocation failure](kernel-audit/backward/memory-limits.json) · [Successful replays](kernel-audit/backward/training.json)

## Reproduction

Both checkpoint policies reproduced all 288 adapters, optimizer state and RNG after restarting the reduced-width three-pass model in a fresh process. On the full-width model, the fastest replay matched all five losses and every development document, sampled logit and prompt record. These experiments measure the first five updates. [Regional resume](kernel-audit/backward/region-resume.json) · [Alternate-layer and chunked-loss resume](kernel-audit/backward/half-resume.json)

Use the [pinned Inkling environment](../../INKLING.md). `BASE` is the untrained packed checkpoint. `DATA` contains the fixed prepared splits. Each output directory must be fresh.

```bash
export NVFP4_BACKEND=hybrid CUBLAS_WORKSPACE_CONFIG=:4096:8 INKLING_CUDA_BUDGET_GIB=84
export INKLING_GROUPED_EXPERTS=1 INKLING_TILED_ADAPTER=fp32 INKLING_COMPACT_EXPERT_ACTIVATION=1 INKLING_FUSED_ROW_SCALE=1
python -m unittest test_inkling_backward test_inkling_grouped test_inkling_benchmark
for run in control relative both; do
  rel=0
  conv=0
  if [[ $run != control ]]; then rel=1; fi
  if [[ $run == both ]]; then conv=1; fi
  INKLING_RELATIVE_BIAS=$rel INKLING_SHORT_CONV_DX=$conv python inkling_train.py bench \
    --model "$BASE" --data "$DATA" --out "$OUT/$run" --steps 5 --microbatch 4 \
    --checkpointing --verify-bench-state --bench-dev
done
INKLING_RELATIVE_BIAS=1 INKLING_SHORT_CONV_DX=1 python inkling_train.py bench \
  --model "$BASE" --data "$DATA" --out "$OUT/regions" --steps 5 --microbatch 4 \
  --checkpointing --checkpoint-regions --verify-bench-state --bench-dev
INKLING_RELATIVE_BIAS=1 INKLING_SHORT_CONV_DX=1 python inkling_profile.py backward \
  --model "$BASE" --data "$DATA" --out "$OUT/backward"
INKLING_RELATIVE_BIAS=1 INKLING_SHORT_CONV_DX=1 python inkling_train.py bench \
  --model "$BASE" --data "$DATA" --out "$OUT/alternate-chunk" --steps 5 --microbatch 4 \
  --checkpointing --checkpoint-every 2 --loss-chunk-rows 256 --verify-bench-state --bench-dev
```

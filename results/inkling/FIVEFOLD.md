# Fivefold warm training throughput on RTX Spark N1X

Two independent processes reached **315.36 and 315.80 predicted tokens/s** on standard three-pass Inkling-2-Mini. Both exceeded **315.15**, five times the specified native baseline of **63.03**. The first process took 166.0 s from invocation through evaluation and hashing, the second 167.2 s. Counting every one of the 16 updates, the corresponding rates were **294.13 and 290.35**. Both reproduced the preceding optimized trainer's complete 16-update loss sequence, final adapters and AdamW digest, CUDA RNG, 30 development document losses, sampled logits and eight prompt records. [Step times, settings and state digests](kernel-audit/rank-expansion/steps.json) · [Development comparisons](kernel-audit/rank-expansion/development.json) · [Original native reference](kernel-audit/training.json)

## Workload and timing

Each process started with the same packed checkpoint, tokenizer, corpus order, seed and rank-16 adapters. Each optimizer update covered four 512-position sequences, with the loss computed in 256-row chunks. Timing synchronized CUDA at both boundaries. For the 16-step CUDA Graph trials, steps 1–2 were eager, step 3 captured the graph, and steps 4–16 replayed it. The historical 63.03 result used steps 3–5 of a five-update, activation-checkpointed eager run on the same 2,048-position workload. The fivefold comparison allows changes to checkpointing, kernels, graph capture and memory consumption. The historical third loss was 2.356751, versus 2.355965 in this replay. Bitwise parity applies to this audit against the previous 288.36 trainer. Historical peak allocation was 42.83 GiB. The matched control immediately preceding this audit used 68.42 GiB. [Earlier allocation and graph experiment](ALLOCATION-FILLS.md)

| Configuration | Warm replay, tokens/s | Including capture, tokens/s | All 16 updates, tokens/s | Whole invocation, s | Peak, GiB | Exact vs. preceding trainer |
|---|---:|---:|---:|---:|---:|---|
| Previous optimized graph | 288.36 | 280.96 | 270.03 | 175.6 | 68.42 | Yes |
| Join expert input gradients | 291.84 | 284.37 | 268.94 | 176.5 | 68.42 | Yes |
| Joined gradients, second CUDA stream | 292.35 | 284.61 | 269.65 | 175.6 | 68.42 | Yes |
| Joined gradients + ordered RMS application | 299.84 | 292.28 | 277.65 | 171.3 | 68.42 | Yes |
| Ordered RMS, overlap forward and backward | 299.10 | 290.79 | 278.17 | 171.1 | 68.42 | Yes |
| Ordered RMS + fused attention output gate | 308.08 | 300.58 | 286.70 | 167.3 | 67.30 | Yes |
| Output gate + specialized top-k gradient | 308.07 | 300.28 | 288.08 | 167.2 | 67.30 | Yes |
| Router + dynamic K/V tap prototype | 310.83 | 303.15 | 286.40 | 168.5 | 66.38 | No |
| Router + rank-16 tiles and route permutation | 309.28 | 301.28 | 284.49 | 170.0 | 67.30 | Yes |
| Tiles + decoder normalization casts | 313.97 | 305.59 | 292.64 | 166.0 | 67.30 | Yes |
| Decoder casts + packed gather | 313.34 | 305.28 | 292.44 | 165.3 | 67.29 | Yes |
| Decoder casts + CUTLASS head input gradient | 315.36 | 307.47 | 294.13 | 166.0 | 67.30 | Yes |
| Head CUTLASS, independent repeat | 315.80 | 306.96 | 290.35 | 167.2 | 67.30 | Yes |
| Head CUTLASS + prepared dense weight scales | 317.20 | 308.42 | 294.44 | 165.2 | 67.44 | Yes |
| Prepared scales, independent repeat | 435.08 | 408.70 | 371.37 | 126.4 | 67.44 | Yes |
| Return control, scales rearranged on every call | 601.63 | 572.89 | 535.05 | 95.7 | 67.30 | Yes |
| Return with prepared scales | 601.25 | 573.25 | 536.11 | 97.2 | 67.44 | Yes |

The joined expert gradient writes the rank-16 contribution into the fresh native base input-gradient buffer after BF16 rounding. The output gate uses a table covering all BF16 logits and fuses the gradient of the attention output and the gate logit. The decoder applies the BF16 conversion at the producing normalization for single consumers. The routing path uses eight-bit expert IDs for the stable sort and writes the inverse permutation directly. The selected adapters still share parameters across loop passes. [Expert projection](../../inkling_grouped.py) · [Rank-16 kernel](../../inkling_tile_epilogue.py) · [Output gate](../../inkling_output_gate.py) · [Decoder normalization](../../inkling_rms.py)

For dense CUTLASS GEMMs, the prepared-scale option reuses the frozen weight's SM121a scale layout. Activation scales are still prepared for each input. The derived layout is keyed by tensor identity, version and orientation, waits across streams, and is invalidated at merge, load and device conversion. It is excluded from the checkpoint. The first cache run measured **317.20 tokens/s**, compared with **315.36–315.80** in the two earlier head-CUTLASS runs. In the cache repeat, step latency changed abruptly within the process, from roughly 6.4 s to 3.5–3.8 s. All 13 replay steps are included in the table. The cause of this timing change is unverified. The original two uncached measurements establish fivefold throughput independently. The subsequent uncached and cached runs measured **601.63** and **601.25** tokens/s. Device telemetry accompanies that pair. [Cache implementation](../../cutlass_backend.py) · [Return control](kernel-audit/rank-expansion/return-control.json) · [Return with cache](kernel-audit/rank-expansion/return-cache.json) · [Device samples](kernel-audit/rank-expansion/return-device.csv)

The two return runs differ by 0.06%. The paired measurements give little reason to enable dense scale caching for throughput alone. The selected environment reproduces the cached experiment; setting INKLING_DENSE_SCALES=0 reproduces its lower-memory control. [Direct return-pair comparison](kernel-audit/rank-expansion/return-pair.json)

A fresh run of the original trainer at commit fbb6dae2 in the later machine state measured **67.21 tokens/s**, using the historical five-update protocol. All five losses and the final optimizer, adapter and RNG digests matched its archived run. Against this contemporaneous baseline, the two optimized return runs achieved **8.95×** and **8.95×**. The machine state differed across the campaign. Comparing the late peak directly with 63.03 would combine changes in software and operating conditions. [Historical rerun, hashes and step times](kernel-audit/rank-expansion/historical-return.json) · [Historical rerun device samples](kernel-audit/rank-expansion/historical-device.csv)

## Quality, persistence and inference

All exact trials reproduced 1.838334 nats/target and 6/8 prompts on development after 16 updates. The dynamic K/V experiment first diverged at update two and was excluded. Fifty-one GPU tests passed, including partial and empty expert routes, joined gradients on two streams, and dense-scale cache invalidation. A reduced-width, 24-layer, fixed-three-pass fixture resumed in a fresh process with all 288 adapter tensors and optimizer/RNG state bitwise equal. [GPU tests](kernel-audit/rank-expansion/regression.txt) · [Resume result](kernel-audit/rank-expansion/resume.json) · [Dynamic-tap replay](kernel-audit/rank-expansion/dynamic.json)

The existing third-round standalone checkpoint contains **26,070,385,152 learned text values in 693 packed NVFP4 masters**, plus scale metadata. It is 14,691,687,951 bytes. The present benchmarks train fresh adapters from the initial packed checkpoint and leave the three-round weights intact. On the previously reserved test set, the official mixed checkpoint scored **1.90349 nats/target and 5/8 prompts**, untrained packed **1.97408 and 7/8**, and reloaded round three **1.75759 and 4/8**. Thus adaptation retained a 0.21649 nats/target improvement over the packed starting point, with fewer prompt successes. Round three alone incurred a 0.00586 nats/target live-to-merge cost. [Held-out comparison with paired intervals](full/quality-test.json) · [Standalone coverage and file hashes](full/final-checkpoint.json)

The standalone round-three model reproduced all 3,601,044 sampled logits in a two-sequence, 2,048-token prefill and cached continuation. In a separate ABBA timing check at batch one, 512 prompt tokens and 128 generated tokens, median prefill was 981.30 → 906.73 tokens/s, TTFT 0.522 → 0.568 s, decode 3.40 → 3.50 tokens/s, and end-to-end latency 38.00 → 36.87 s. This inference comparison toggles the settings active in evaluation on identical weights. [Standalone logits](kernel-audit/rank-expansion/standalone.json) · [Individual inference trials](kernel-audit/rank-expansion/inference.json) · [Historical full inference grid](full/inference-packed-before-after.json)

## What still costs time

| Path in the full trainer | What the measurements support | Next experiment |
|---|---|---|
| Routed base GEMMs | The head-CUTLASS run submitted 192 native grouped calls per update. They accounted for 25.05 trillion logical FLOPs and 678 ms in traced wrapper intervals. Routes have different expert counts and row lengths. | Compare grouped schedules on the same captured routing histogram, then replay training. Measure tail tiles and the cost of packing before increasing GEMM tile size. |
| Expert LoRA | Joining the native base input gradient and the rank-16 adapter input gradient saved a full BF16 intermediate and its addition. Native FP4 handles the base product. The learned low-rank update still performs BF16 products and ordered weight-gradient reductions. | Look next at the contractions into rank 16. There were 192 instrumented calls, totaling 285 ms. Preserve empty experts and the reduction order across loop passes. |
| Routing, normalization and gates | Byte-sized stable sort keys, a direct inverse permutation, an attention output gate and selected normalization casts passed complete update replay. Packing each token once before the eight-way gather also passed, but its measured speed was lower. | Fuse adjacent reads and writes where the same value has one consumer. The first sliding-loop pass shares one normalization result across three backward paths and needs its original accumulation order. |
| Attention and dynamic K/V | The dynamic convolution prototype cut peak allocation to 66.38 GiB. It passed synthetic value and gradient checks but diverged on the second real update. | Compare upstream gradients at every full-attention K/V call with actual route and window layouts before promoting the prototype. |
| Vocabulary head and loss | The previous hybrid dispatcher sent eight wide input-gradient GEMMs to the warp kernel. Selecting CUTLASS for these shapes removed this fallback. Loss reductions still operate in 256-row chunks. | Benchmark a vocabulary-tiled softcapped loss with native packed head forward and input gradient. Preserve per-token scaling and include the cost of recomputing logits in backward. |
| Checkpointing, memory and I/O | The instrumented head-CUTLASS run retained 6.21 GiB exclusively for message gates and 1.00 GiB for dynamic convolutions before backward. On the same machine, demand-paged loads took 5.61–5.86 s warm. Overlapping a single writer with the next shard copy reduced median save latency from 21.15 to 17.94 s at about 0.75 GiB additional host RSS. | On a smaller memory budget, recompute gate intermediates before whole expert projections. Keep OS read-ahead and bounded single-writer staging as separate round-level choices. Report snapshot latency and peak memory alongside tokens/s. |

The selected graph contains **25,141 nodes**, including **24,036 kernel launches**, versus 30,354 nodes and 28,481 launches in the preceding trainer. Its separate eager trace submitted 587 dense and 192 grouped native FP4 GEMMs. A recorded kernel name establishes dispatch. [Selected graph inventory](kernel-audit/rank-expansion/graph.json) · [Previous graph inventory](kernel-audit/short-conv/nodes-no-fill.json) · [Native wrappers](kernel-audit/rank-expansion/training-native-summary.json)

The component profile uses eager instrumentation and saved-tensor hooks. Inclusive CUDA intervals can overlap and include host gaps. The raw native trace counts submitted work. Tensor Core activity, achieved memory bandwidth and occupancy require hardware counters. The fivefold result measures warm training throughput on this N1X. [Component profile](kernel-audit/rank-expansion/components.json) · [Backward operator profile before these changes](kernel-audit/rank-expansion/backward.json) · [Saved tensor ownership](kernel-audit/rank-expansion/head-cutlass-saved.json) · [NVIDIA profiling guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)

## Related implementations and how they apply here

- NVIDIA's CUTLASS example 79d implements grouped block-scaled NVFP4 GEMM on the SM120 family. It provides upstream schedule and scale-layout references. This repo compiles for SM121a and measures the actual routed shapes, including backward. The useful comparison is matched SFA/SFB preparation plus the GEMM on N1X. [NVIDIA example 79d](https://github.com/NVIDIA/cutlass/blob/main/examples/79_blackwell_geforce_gemm/79d_blackwell_geforce_nvfp4_grouped_gemm.cu) · [Blackwell instruction families](https://github.com/NVIDIA/cutlass/blob/main/media/docs/cpp/blackwell_functionality.md)
- MegaBlocks implements dropless block-sparse MoE training and grouped GEMMs. Its treatment of uneven expert sizes is relevant to the remaining partial tiles. A comparison here must include adapter gradients, token permutation and fixed graph capacity. [MegaBlocks](https://github.com/databricks/megablocks)
- Apple's Cut Cross-Entropy streams vocabulary tiles for the target logit and log-sum-exp. A local implementation would need Inkling's softcap and packed head input gradient. Any gradient filtering would need a separate quality comparison. [Cut Cross-Entropy](https://github.com/apple/ml-cross-entropy)
- NVIDIA's Nemotron 3 Super report uses two-dimensional weight scaling and transformed or stochastically rounded gradient operands for NVFP4 training. Those are candidates for a separate precision experiment. Here the frozen backbone persists as packed NVFP4, and BF16 rank-16 adapters are merged and requantized between rounds. [Nemotron 3 Super report](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3-Super-Technical-Report.pdf)
- PyTorch's asynchronous checkpoint recipe separates training-thread staging, memory pressure and background storage writes. Our round-level measurements include transfer, serialization and atomic publication on local ext4. They measure application-visible completion with the page cache. [PyTorch asynchronous checkpoint recipe](https://docs.pytorch.org/tutorials/recipes/distributed_async_checkpoint_recipe.html) · [Local checkpoint write measurements](EXPERT-GRADIENTS.md) · [Local load measurements](EXPERT-TRAFFIC.md)


## Reproduction

Use the repository's pinned environment and local model/data paths. Build the CUTLASS shared library from this revision to use prepared dense scales. Each training run needs a fresh output directory. The native trace is taken on the second eager update. Rebuild the CUDA Graph after changing a kernel option.

```bash
INKLING_BUILD_GROUPED_VARIANTS=1 bash build_cutlass.sh
source results/inkling/kernel-audit/rank-expansion/selected.env
bench=(bench --model "$BASE" --data "$DATA" --steps 16 --microbatch 4 --loss-chunk-rows 256 --cuda-graph --skip-empty-fill --verify-bench-state --bench-dev)
INKLING_DENSE_SCALES=0 python inkling_train.py "${bench[@]}" --out "$OUT/control"
python inkling_train.py "${bench[@]}" --out "$OUT/selected"
python inkling_train.py "${bench[@]}" --out "$OUT/repeat"
python inkling_timings.py training "$OUT/control" "$OUT/selected" --verify-replay --out "$OUT/compare.json"
INKLING_JOIN_EXPERT_DX=0 INKLING_RANK_TILES=0 python inkling_rank_layout_probe.py --model "$BASE" --adapters "$ROUND1_ADAPTERS" --data "$DATA" --layer 11 --out "$OUT/rank-tiles.json"
python inkling_decode_compare.py --feature rank-training --model "$FINAL" --data "$DATA" --batch 1 --prompt-tokens 512 --new-tokens 128 --repeats 2 --out "$OUT/decode.json"
```

The library build requires the pinned CUTLASS checkout through `CUTLASS_DIR`. Use the row-gain grouped variant from the existing Inkling build, or build it with `INKLING_BUILD_GROUPED_VARIANTS=1`. The selected environment and trace are published with the experiment. Weights, optimizer snapshots and corpus files remain on the local machine. [Selected settings](kernel-audit/rank-expansion/selected.env) · [Native trace](kernel-audit/rank-expansion/training-trace.json) · [Model and dataset pins](../../INKLING.md)

# Inkling training with NVFP4 LoRA masters

**Decision. Keep BF16 adapters as the default.** The frozen packed candidate improved warm speed by 2.07% in the first matched block and 0.95% in the repeat, below the 5% threshold in both. Its held-out loss increased both with live adapters and after the standalone merge. Round two, round three and their conditional inference grid were therefore skipped.

## Held-out quality after round one

| Fresh-process evaluation | BF16 nats/token | Packed nats/token | Packed − BF16 | One-sided 95% upper bound | Prompt score, BF16 → packed |
| --- | ---: | ---: | ---: | ---: | --- |
| Live adapters | 1.760389 | 1.766409 | +0.006020 | +0.009389 | 5/8 → 6/8 |
| Reloaded standalone merge | 1.763512 | 1.767683 | +0.004171 | +0.007019 | 6/8 → 5/8 |

Each of 64 previously unused WikiText documents contributed 512 predictions, for 32,768 targets. All document hashes were disjoint from train, development and the historical test split. The interval resamples paired documents 10,000 times, sums paired negative log-likelihood differences and divides by the sampled target count. Both upper bounds had to be at most zero. Neither passed. The eight forced-choice prompts are a separate fixed regression suite. [Split hashes](packed-adapters/confirmation-split.json) · [Live document pairs](packed-adapters/quality-live.json) · [Reloaded document pairs](packed-adapters/quality-merged.json)

### Storage and arithmetic contributions

| Change after 128 matched updates | Live delta nats/token | Live upper 95% | Merged delta nats/token | Merged upper 95% |
| --- | ---: | ---: | ---: | ---: |
| BF16 → packed storage, same decoded products | +0.003502 | +0.006160 | +0.002379 | +0.005110 |
| Decoded → hybrid products, same storage policy | +0.002518 | +0.005718 | +0.001792 | +0.004233 |

Packed storage accounted for the larger share of the observed confirmation increase. Kernel arithmetic contributed the remaining difference after training on the same batches. On development data the live arithmetic difference had the opposite sign, 1.754702 → 1.754453 nats/token. The candidate remained frozen throughout these comparisons. [Live storage](packed-adapters/storage-live.json) · [Live arithmetic](packed-adapters/arithmetic-live.json) · [Merged storage](packed-adapters/storage-merged.json) · [Merged arithmetic](packed-adapters/arithmetic-merged.json)

## Training and evaluation conditions

All runs use the same standalone NVFP4 starting checkpoint from the `d20e46e3` trainer, fixed three passes through the loop, rank 16, alpha 32, 2,048 predicted positions per AdamW step, microbatch 4, 512-token sequences and 256-row loss chunks. The text backbone has 693 physical masters representing 26,070,385,152 learned weights. The adapters add 406,142,976 learned coefficients across 6,288 physical attention and expert matrices. The 192 projection modules store 384 factors, with each expert group stacked along its own axis. Each loop pass uses the same factors.

Between updates the packed trainer retains two E2M1 codes per byte, one E4M3 block scale per 16 consecutive values, and one FP32 gain per expert or dense factor. BF16 factors occupy 812,285,952 bytes. Packed factors occupy 228,505,728 bytes, a 71.87% reduction including scales. AdamW's two BF16 moments take another 1,624,571,904 bytes in either trainer. Decoded weights and gradient leaves have update-scoped lifetimes. CUDA Graph replay reuses its private memory pool. The runtime audit counts live factor attributes and optimizer references separately from allocator reservations.

The optimizer skips a factor whose gradient is absent. An expert receiving zero rows inside an active stacked factor has a zero gradient and still participates in the existing AdamW moment and decay equations. Updated values use the same fused PyTorch AdamW semantics as the control. The implementation reduces each expert's maximum and repacks in 512-element Triton tiles. The stochastic draw depends on the training seed, round, physical factor name, optimizer step and logical element offset. All-zero B factors decode to zero. A named training snapshot carries codes, scales, gains, optimizer moments and RNG state. A merged checkpoint contains ordinary backbone shards in the existing standalone format.

## Fresh-process speed qualification

| Run in execution order | Warm tokens/s | Capture-inclusive tokens/s | All 16 updates tokens/s | Peak allocated GiB |
| --- | ---: | ---: | ---: | ---: |
| BF16 control 1 | 600.61 | 573.35 | 537.65 | 67.44 |
| Packed candidate 1 | 612.72 | 582.38 | 548.49 | 67.57 |
| Packed candidate 2 | 613.81 | 583.15 | 550.70 | 67.57 |
| BF16 control 2 | 601.03 | 573.67 | 539.14 | 67.44 |

Warm replay counts steps 4–16. Capture-inclusive throughput also counts step 3, and all-update throughput includes the two eager steps. Each rate divides total predicted positions by the sum of the corresponding step times. The paired gains were 2.02% and 2.13%. Busy-sample median SM clocks ranged from 2,411 to 2,431 MHz, median power from 48.16 to 48.80 W, and every trial recorded a median of 67°C and 96% utilization. The outer controls differed by 0.07%. This block failed the 5% warm threshold.

On eager step 2 the packed optimizer recorded 37.60 and 53.86 ms for repacking, 29.75 and 28.26 ms for fused AdamW, and less than one millisecond for staging. These events are outside the warm replay window. The candidate averaged about 3.34 s per warm update. Reaching the 5% gate at the measured control rate requires about 3.25 s, another 0.09 s per update. The remaining time includes the native backbone, attention, routing, backward and optimizer. The packed weights save 583,780,224 bytes between steps. Activations, gradients and workspace still dominate the observed peak allocation. [Individual update traces, native dispatch and device telemetry](packed-adapters/traces/)

A second fresh-process control–candidate–candidate–control block followed the long-round operating shift. Warm rates were **332.37 / 333.45 / 336.86 / 331.65** predicted tokens/s. The two individual gains were 0.32% and 1.57%, averaging 0.95% by pooled block rates. Busy-sample medians were about 39–40 W and 65–66°C. Both complete qualification blocks missed the speed gate. All runs and their telemetry are retained. [Both qualification blocks](packed-adapters/training.json)

### Complete round wall time

| 128 steps with merge, evaluation and save | BF16 seconds | Packed seconds |
| --- | ---: | ---: |
| With milestone diagnostics, trainer timer | 677.50 | 651.95 |
| Without milestone diagnostics, fresh-process wall clock | 1,002.62 | 1,114.97 |

The production wall measurement runs from OS process start through exit, including interpreter startup, training, merge and save. The BF16 control switched from about 600 to 320 warm tokens/s during the round. The packed run remained near 338 tokens/s. The clean packed process took 112.35 s longer in this pair. The mid-control shift prevents isolating the adapter's effect on full-round wall time. The diagnostics-on measurement uses the trainer's internal timer and additionally recaptures graphs around sampled updates. All 128 losses and both live and merged development evaluations matched their diagnostics-free counterparts in each configuration. [Process wall times](packed-adapters/round-wall.json) · [Per-update traces](packed-adapters/traces/) · [Round measurements](packed-adapters/training.json)

## Development selection and kernel measurements

Storage and arithmetic have independent switches. `--adapter-storage nvfp4` alone selects the decoded reference. `--adapter-kernel fused` fuses the expansion decode. `direct` reads packed factors in both expert contractions and expansions. The `hybrid` implementation uses packed contraction for both operands' orientations, the fused expansion for the down projection's width-1,152 input gradient, and decoded expansion for the remaining geometries. Dense attention uses the decoded path. The backbone uses native block-scaled FP4 products. The selected expert adapter contractions decode into BF16 Tensor Core operands and use FP32 accumulation.

| Sixteen-update development run | Warm predicted tokens/s | Development nats/token |
| --- | ---: | ---: |
| BF16 control, initial | 587.24 | 1.838334 |
| Packed, decoded products, refit scales | 582.51 | 1.840232 |
| Packed, decoded products, preserve scales | 573.13 | 1.840833 |
| Packed, fused expansion, two fresh processes | 518.91 / 557.13 | 1.840232 |
| Packed, direct reads throughout expert products | 570.37 | 1.837482 |
| Packed, hybrid reads | 613.22 | 1.837482 |

The direct and hybrid pilots produced identical final state digests. The fused-expansion runs reproduced the decoded reference's 16 losses and final state digest. Packed contraction changes the accumulation order. Its development trajectory differed from the decoded reference. Refit scales and hybrid kernels were frozen using development measurements before either candidate confirmation evaluation. [Frozen configuration, measurements and digests](packed-adapters/frozen.json)

| Loop layer 11, CUDA event median in ms | Decoded | Packed reads | Native FP4 including weight prep |
| --- | ---: | ---: | ---: |
| Up projection, forward contraction | 0.97 | 0.42 | 5.40 |
| Down projection, forward contraction | 0.53 | 0.19 | 2.37 |
| Up projection, forward expansion | 0.77 | 0.78 | 4.76 |
| Down projection, input-gradient expansion | 0.40 | 0.37 | 2.91 |
| Up projection, input-gradient expansion | 0.94 | 3.19 | 5.63 |

The probe replayed actual input activations, routing and trained factors on physical layers 0, 11 and 23. The upstream gradient was seeded. Prepared and preparation-inclusive native times cover activation packing, aligned shapes, orientation-specific weight/scale preparation, dispatch, and result conversion. Native rank-16 expansion pads K to 64. The trace includes active and padded geometry, CUDA event samples and errors against decoded products. Nsight hardware counters were unavailable on this N1X WSL system. Reported byte counts describe operand geometry. [Per-operation results and expert counts](packed-adapters/products.json)

## What changes during an update

At steps 1, 16, 64 and 128 the audit sampled physical layers 0, 11 and 23, including their attention projections and the experts with the most and fewest routed assignments on that update. It evaluated both scale policies on the same post-AdamW target and rounding draw. Layer outputs were sampled during the forward pass of the milestone update. The code-change statistic compares the actual four-bit nibbles. A block scale can move even when a nibble stays fixed. Saturation means the code magnitude reached the outer E2M1 level.

| Step 128, refit scales | Unchanged codes | Outer codes | Rounding error / intended update, L2 |
| --- | ---: | ---: | ---: |
| Attention A | 97.92% | 12.97% | 11.59 |
| Most-routed expert A | 97.44% | 15.03% | 11.78 |
| Least-routed expert A | 99.65% | 18.05% | 56.85 |
| Attention B | 91.60% | 17.09% | 3.31 |
| Most-routed expert B | 91.30% | 17.23% | 3.13 |
| Least-routed expert B | 97.26% | 16.29% | 5.10 |

The error numerator compares the decoded packed result with the temporary BF16 AdamW target. The denominator compares that target with the decoded input to the optimizer. On the first update the sampled A targets had zero net BF16 movement, so their relative errors are undefined. Refit nevertheless changed approximately 2.4–2.5% of their codes. The absolute squared errors and both policies' records are published for each milestone. [Rounding observations](packed-adapters/traces/)

Across the three matched training trajectories, sampled expert-block outputs coincided before update 1 because B was zero. At update 128 the relative L2 difference on the early, looped and late layers was 0.239 / 0.508 / 0.339 for BF16 versus decoded packed storage, and 0.167 / 0.512 / 0.371 for decoded versus hybrid arithmetic. These comparisons include the accumulated training trajectory and routing decisions. For a single operation on identical encoded weights, use the per-operation probe. [Milestone errors and round measurements](packed-adapters/training.json)

The optimizer-boundary and snapshot audit found 384 packed factors, 384 moment entries and zero adapter tensors in the exported 2,578 tensors. The standalone manifest still covers all 693 masters. A separate process remerged the final training snapshot and reproduced all 14,664,618,804 tensor bytes across 30 shards, as well as the development evaluation. [Remerge verification](packed-adapters/remerge.json) [Persistence audit](packed-adapters/persistence.json)

A fresh full-model process loaded the step-1 packed snapshot and reproduced step 2. Its loss, SHA-256 of all factor bytes and optimizer moments, rounding iteration and CUDA RNG matched. A separate 24-layer fixture exercised three shared passes and accumulated microbatches across fresh processes. All 56 GPU regression tests passed, including inactive-expert momentum, an absent factor gradient, zero initialization, stochastic boundaries, partial tiles, and graph replay after changing packed bytes. [Full-model verification](packed-adapters/full-resume.json) · [Fixture verification](packed-adapters/resume.json) · [GPU regressions](packed-adapters/regression.txt)

## Reproduction

In the repository's ARM64 CUDA training environment, set `BASE` to the local prepared checkpoint, `DATA` to the pinned token arrays, `RAW` to the original pinned WikiText parquet directory, `PRIOR` to the prior round's trained BF16-adapter snapshot used by the route probe, and `RUN` to a fresh local directory. Run this command from the repository root.

```bash
REPEAT_QUALIFICATION=1 bash results/inkling/packed-adapters/reproduce.sh
```

For a single packed training round on the frozen configuration use the following command.

```bash
source results/inkling/kernel-audit/rank-expansion/selected.env
python inkling_train.py train --model "$BASE" --data "$DATA" --out "$RUN/packed-training" \
  --adapter-storage nvfp4 --adapter-kernel hybrid --adapter-scales refit \
  --round 1 --steps 128 --save-every 128 --microbatch 4 --loss-chunk-rows 256 \
  --cuda-graph --skip-empty-fill
```

The training snapshots, merged shards, activation samples and token arrays remain local. Published evidence contains measurement records, hashes and aggregate errors. All hardware measurements here used one RTX Spark N1X under WSL2. The previously published WikiText test set remains a historical comparison.

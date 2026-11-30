# Inkling-2-Mini training results

Round 3 had the lowest reloaded development loss (1.74410 nats/token). The standalone, adapter-free checkpoint contains all 26,070,385,152 learned text values in 693 packed NVFP4 masters. The fixed three-pass model ran on an RTX Spark N1X under ARM64 WSL2. [Checkpoint manifest and hashes](full/final-checkpoint.json) · [Development selection](full/final-selection.json)

## Quality

Each split contains 30 disjoint WikiText articles and 15,360 predicted tokens. The test documents were first scored after checkpoint selection. The eight forced-choice prompts use the official chat template and are shared across splits. Lower loss is better. [Development scores](full/quality-dev.json) · [Held-out scores and paired intervals](full/quality-test.json)

| State | Development nats/token | Test nats/token | Test perplexity | Prompts correct |
| --- | ---: | ---: | ---: | ---: |
| Official mixed release | 1.89656 | 1.90349 | 6.709 | 5/8 |
| Untrained packed | 1.95971 | 1.97408 | 7.200 | 7/8 |
| Round 1, live adapter | 1.75489 | 1.76584 | 5.846 | 5/8 |
| Round 1, merged and reloaded | 1.75827 | 1.76763 | 5.857 | 6/8 |
| Round 2, live adapter | 1.74747 | 1.75930 | 5.808 | 5/8 |
| Round 2, merged and reloaded | 1.75277 | 1.75930 | 5.808 | 5/8 |
| Round 3, live adapter | 1.74444 | 1.75173 | 5.765 | 5/8 |
| Round 3, merged and reloaded | 1.74410 | 1.75759 | 5.798 | 4/8 |

Conversion changed test loss by +0.0706 [+0.0621, +0.0794] nats/token. The selected checkpoint’s test loss minus the mixed release was -0.1459 [-0.1632, -0.1292]. Its cumulative gain from the untrained packed model was +0.2165 [+0.2008, +0.2319]. Intervals are 95% paired bootstrap intervals from 5,000 resamples of documents. These measurements cover next-token prediction on this corpus and the eight scored prompts.

| Round | Live gain from prior base | Merge cost | Gain retained after merge |
| ---: | ---: | ---: | ---: |
| 1 | +0.2082 [+0.1933, +0.2233] | +0.0018 [-0.0027, +0.0065] | +0.2065 [+0.1928, +0.2208] |
| 2 | +0.0083 [+0.0026, +0.0140] | −0.000004 [-0.0046, +0.0044] | +0.0083 [+0.0024, +0.0138] |
| 3 | +0.0076 [+0.0027, +0.0123] | +0.0059 [+0.0005, +0.0108] | +0.0017 [-0.0028, +0.0062] |

Positive gain means the loss fell. Positive merge cost means the loss rose when the live adapters were folded into the packed masters. Each row compares against the preceding standalone checkpoint.

## Training

Training used 128 updates per round, 2,048 predicted positions per update and a new rank-16, alpha-32 adapter for each targeted physical matrix. All three rounds used native compute, microbatch four and activation checkpointing. Rate and step latency use updates 3–128. Wall time includes model setup, evaluation, snapshots, merge and save. [Round timings](full/round-timings.json) · [Microbatch trials](full/batch-selection.json)

| Round | Positions/s | Median step, s | p95 step, s | Peak GPU, GiB | Round wall, min | Merge, s | Save, s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 40.30 | 50.91 | 56.57 | 50.35 | 118.88 | 103.42 | 28.26 |
| 2 | 23.07 | 96.04 | 107.40 | 50.15 | 204.17 | 191.83 | 33.33 |
| 3 | 21.06 | 97.14 | 109.74 | 50.19 | 225.23 | 185.32 | 30.19 |

The hardware comparison used the same packed weights, input quantization, training rows, seed, adapters, microbatch two and checkpointing. Each trial ran eight updates, with timings taken from the last six. Native input gradients requantize the transposed master. Cached BF16 gradients use a transpose of the decoded weights. [First comparison](full/training-comparison.json) · [Reverse-order comparison](full/training-reverse-comparison.json) · [Additional cached-BF16 microbatch-one trial](full/bf16-microbatch-one.json)

| Order | Native positions/s | Cached BF16 positions/s | Native / BF16 | Native / BF16 peak GPU, GiB |
| --- | ---: | ---: | ---: | ---: |
| BF16 first | 38.88 | 20.90 | 1.86× | 40.44 / 62.65 |
| Native first | 21.30 | 10.93 | 1.95× | 40.44 / 62.64 |

The native tuning sweep selected microbatch four at a median 49.89 s/update. Cached BF16 microbatch one ran at 10.23 positions/s, with a median 199.52 s/update. Cached BF16 microbatch four exceeded the 84 GiB allocator budget. [Allocation failures](full/training-trials/oom.json)

Both backends ran more slowly in the later trials. During the reverse-order runs, Windows also reported median summed 3D-engine activity of 14–15% outside the VM. The native throughput advantage held in both orders. Absolute rates varied substantially on this shared machine. [Host GPU sampling](full/host-gpu-sampling.json)

## Inference and checkpoint I/O

Greedy, cached generation used 128 output tokens per sequence with DSpark disabled. Each cell gives a median of three warmed, synchronized runs. Prefill includes first-token selection, and decode throughput counts the subsequent 127 tokens across all sequences. Request time excludes tokenization. For the 2,048-token shape, each 512-token input was repeated four times. [Official versus selected](full/inference-before-after.json) · [Initial packed versus selected](full/inference-packed-before-after.json)

| Batch × prompt | Model | TTFT, s | Prefill, tokens/s | Decode, tokens/s | Request median / p95, s |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 × 512 | Official | 11.80 | 43.4 | 1.14 | 123.30 / 123.31 |
| 1 × 512 | Packed initial | 2.85 | 179.7 | 4.35 | 32.07 / 32.20 |
| 1 × 512 | Packed round 3 | 5.17 | 99.1 | 3.23 | 44.44 / 45.13 |
| 1 × 2,048 | Official | 20.91 | 97.9 | 1.12 | 134.34 / 134.73 |
| 1 × 2,048 | Packed initial | 10.79 | 189.9 | 4.38 | 39.76 / 39.90 |
| 1 × 2,048 | Packed round 3 | 20.61 | 99.4 | 3.18 | 60.58 / 60.72 |
| 2 × 512 | Official | 14.23 | 72.0 | 1.21 | 223.69 / 225.05 |
| 2 × 512 | Packed initial | 4.88 | 209.9 | 8.19 | 35.90 / 35.92 |
| 2 × 512 | Packed round 3 | 9.06 | 113.1 | 5.25 | 57.32 / 57.42 |
| 2 × 2,048 | Official | 30.79 | 133.0 | 1.20 | 242.44 / 242.99 |
| 2 × 2,048 | Packed initial | 20.02 | 204.6 | 7.84 | 52.44 / 52.66 |
| 2 × 2,048 | Packed round 3 | 38.18 | 107.3 | 5.17 | 87.34 / 87.84 |

The release uses Transformers eager BF16 expert computation. The packed model uses native FP4 projections, indexed expert decode and fused value unpack. The before/after comparison includes those backend differences. The same-checkpoint kernel experiments isolate the effect of the indexed kernel and of fused unpack. [Kernel experiments and traces](EXPERIMENT.md#packed-checkpoint-verification-and-optimization)

The earlier initial-checkpoint run was faster than the later selected-checkpoint run. To measure the effect of training on inference speed under comparable conditions, a second experiment alternated freshly loaded initial and final checkpoints three times each. With a 512-token prompt at batch one, median decode was 3.236 tokens/s initially and 3.238 after training. Median request times were 44.40 and 44.39 s. Each reload reproduced its original sampled logits. At batch two with 2,048-token prompts, the final checkpoint had a slower first token than the official release, even though it finished the full request sooner. [Alternating checkpoint trials](full/alternating-checkpoints.json)

| Format | Weight shards, bytes | Cold-hinted load, s | Warm load, s |
| --- | ---: | ---: | ---: |
| Mixed release | 19,526,019,168 | 157.91 | 149.34 |
| Packed initial | 14,665,463,048 | 7.75 | 6.05 |
| Packed selected | 14,665,463,048 | 9.17 | 7.21 |

The selected directory totals 14,691,687,951 bytes including tokenizer and configuration. Import and conversion stages took 163.25 s excluding quality checks. The initial save took 29.50 s. The source includes the vision tower and lives on NTFS through WSL. The packed model lives on WSL ext4. Cold loads use a file-cache eviction hint, and host-to-device transfers are included. All model layers stayed on the GPU during training and inference. [Preparation timings](full/preparation.jsonl) · [Final cold load](full/load-final/cold.json) · [Final warm reload](full/load-final/warm.json)

Adapter optimization, reductions and some operators use higher precision. Every learned text master in the standalone checkpoint is packed NVFP4 with scale metadata. The profile records native launches, SASS instructions and CUDA stream intervals. CUPTI supplied no hardware kernel timestamps on this system, so achieved peak-FP4 utilization is unmeasured. [Timing method](full/profiles/summary.json) · [Native instructions](native-instructions.txt) · [Reproduction commands](../../INKLING.md)

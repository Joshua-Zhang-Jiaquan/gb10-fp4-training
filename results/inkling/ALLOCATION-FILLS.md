# Allocation initialization and training throughput on RTX Spark N1X

The fixed-three-pass Inkling trainer reached **288.36 predicted tokens/s** on RTX Spark N1X, **4.58×** the original 63.03. One update covers 2,048 predicted positions. The fivefold target is 315.15 tokens/s and needs **0.60 s less per update**. The fastest verified configuration reproduced all 16 losses, final adapter and optimizer state, CUDA RNG, all development document losses, prompt scores and sampled logits. [Step timings and digests](kernel-audit/short-conv/fill-steps.json) · [Kernel and layout audit](SHORT-CONVOLUTION.md)

## Full-model experiment

PyTorch's deterministic algorithms fill allocations from operations such as `empty` with sentinel values by default. A CUDA Graph inventory revealed thousands of fill kernels per update. The new `--skip-empty-fill` option switches off those sentinel writes. Deterministic algorithms, explicit zeros and other requested initializers remain active. Any kernel using this option must initialize the tensor elements that downstream operations consume. The default keeps PyTorch's sentinel behavior. [PyTorch deterministic memory initialization](https://docs.pytorch.org/docs/2.15/deterministic.html) · [Trainer](../../inkling_train.py)

Each run started in a fresh process with the same initial NVFP4 masters, seed, corpus and rank-16 BF16 adapters. The three-pass trainer used four 512-position sequences, a 256-row chunked loss and AdamW. The first two updates ran eagerly and update three captured the graph. Warm throughput uses all 13 replays on updates 4–16. The whole invocation includes setup, warmup, evaluation and final-state hashing. In chronological order the allocation comparison ran fused with fills, fused without fills, and fused with fills restored. The original convolution control was measured between the first two. One later run cached repeated decoded control values within the update.

| Configuration | Warm replay, tokens/s | Including capture, tokens/s | All 16 updates, tokens/s | Whole invocation, s | Peak allocated, GiB | Exact replay |
|---|---:|---:|---:|---:|---:|---|
| Previous static convolution | 232.52 | 226.99 | 218.90 | 211.01 | 68.42 | Yes |
| Fused convolution | 246.05 | 240.27 | 232.02 | 202.23 | 68.42 | Yes |
| Fused, allocation fills skipped | 288.36 | 280.96 | 270.03 | 175.59 | 68.42 | Yes |
| Fused, fills restored | 244.90 | 239.00 | 230.59 | 203.16 | 68.42 | Yes |
| Fused, fills skipped, control values cached | 286.19 | 279.21 | 268.49 | 175.56 | 68.29 | Yes |

The no-fill run alone reached **288.36** versus **246.05** and **244.90** in the surrounding filled runs. Its median replay was **7.106 s**, range **7.021–7.159 s**. Development was **1.83833 nats/token** and 6/8 prompts on the selected trial. The option also passed 45 GPU regression tests and fresh-process resume for 288 adapter tensors on the reduced three-pass fixture. These are checks of the tested routes, shapes and backend configuration. New kernels can still be validated with sentinel fills enabled. [First comparison](kernel-audit/short-conv/empty-fill.json) · [Restored control](kernel-audit/short-conv/empty-fill-repeat.json) · [Cached controls](kernel-audit/short-conv/cached-controls.json) · [Regression tests](kernel-audit/short-conv/empty-fill-regression.txt) · [Fresh-process resume](kernel-audit/short-conv/empty-fill-resume.json)

## Captured graph and remaining costs

| Captured optimizer update | All nodes | Kernel nodes | Symbols containing FillFunctor |
|---|---:|---:|---:|
| Original convolution, filled | 49,118 | 47,245 | 18,489 |
| Fused convolution, filled | 46,830 | 44,957 | 17,609 |
| Fused convolution, allocation fills skipped | 30,354 | 28,481 | 1,133 |

The CUDA driver enumerated the real graph after capture in separate three-update runs. Skipping sentinel initialization removed **16,476 kernel nodes**. The symbol counts include explicit fill operations, and the driver supplies node types and names without hardware timestamps. The synchronized full-step comparisons measure the speedup. [Unfilled graph inventory](kernel-audit/short-conv/nodes-no-fill.json) · [Filled inventory](kernel-audit/short-conv/nodes-selected.json) · [Original inventory](kernel-audit/short-conv/nodes-control.json)

| Eager instrumented phase | Fused with fills, s | Fused without fills, s |
|---|---:|---:|
| Model forward | 3.546 | 2.953 |
| Vocabulary objective | 0.177 | 0.154 |
| Backward | 5.057 | 4.221 |
| AdamW | 0.051 | 0.047 |

Expert forward still occupied **0.94 s** and sliding attention **0.78 s** inclusive. The 96 grouped base forward calls and 96 grouped base input-gradient calls together occupied **0.81 s**, including operand preparation. Expert BF16 adapter contractions and residual attention backward remain separate targets. The measured CUDA graph specifies the launch inventory; scheduling, memory traffic and the unmeasured device occupancy still limit claims about theoretical FP4 peak. [Latest phase profile](kernel-audit/short-conv/no-fill-components.json) · [Convolution, memory-cap experiments and related work](SHORT-CONVOLUTION.md)

## Stable expert ordering

The unfilled graph still contains CUDA radix-sort kernels. Two observed layer-11 routing maps each had 16,384 token-to-expert assignments. A byte key can represent all 128 expert IDs here. A direct inverse writes each original index to its unique position. Both variants preserved the sorted permutation, per-expert end offsets and inverse permutation. The table gives nine-trial medians for the complete ordering operation. It excludes the expert GEMMs and gradient computation. Even extending the larger observed saving from the combined variant across all 48 logical calls would save about 34.71 ms per update; this extrapolation assumes the two routes are representative. Leave this off the training path and prioritize larger costs. [Probe](../../inkling_route_order_probe.py) · [Measured routes and individual samples](kernel-audit/short-conv/route-order.json)

| Route | Current, ms | Direct inverse, ms | Byte keys, ms | Both changes, ms |
|---|---:|---:|---:|---:|
| 1 | 0.948 | 0.467 | 0.491 | 0.225 |
| 2 | 0.808 | 0.480 | 0.575 | 0.274 |

## Reproduction

Source the existing selected kernel settings and use the same local base and tokenized corpus. The fastest run used `--skip-empty-fill`. Use separate output directories. To retain a driver-readable graph, add `--graph-inventory` in a dedicated three-update bench.

```bash
source results/inkling/kernel-audit/short-conv/selected.env
bench=(bench --model "$BASE" --data "$DATA" --cuda-graph --steps 16 --microbatch 4 --loss-chunk-rows 256 --verify-bench-state --bench-dev)
python inkling_train.py "${bench[@]}" --out "$OUT/filled"
python inkling_train.py "${bench[@]}" --skip-empty-fill --out "$OUT/unfilled"
python inkling_train.py "${bench[@]}" --skip-empty-fill --cache-controls --out "$OUT/cached"
python inkling_route_order_probe.py --model "$BASE" --data "$DATA" --layer 11 --out "$OUT/routing.json"
python inkling_timings.py training "$OUT/filled" "$OUT/unfilled" --verify-replay --out "$OUT/parity.json"
```

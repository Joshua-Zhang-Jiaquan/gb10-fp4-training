# Sliding-attention training on RTX Spark N1X

The full fixed-three-pass trainer reached **224.74 predicted tokens/s after graph capture**, up from **219.42**. Including capture, updates 3–16 ran at **219.58 versus 214.55**. Each update used four sequences of 512 targets with the same NVFP4 base and rank-16 adapters. Across all 16 updates, losses, adapter and optimizer state, RNG, development document losses, scored prompts and sampled logits matched. The replay rate is **3.57×** the original 63.03 tokens/s. The fivefold goal is 315.15 tokens/s and still requires 2.61 s less per 2,048-target update. These measurements are from N1X under WSL2. [Step timings and state digests](kernel-audit/attention-tiles/graph-steps.json) · [Earlier selected configuration](HEAD-CLIPPING.md)

## Full trainer

| Graph configuration | Including capture, updates 3–16, tokens/s | After capture, updates 4–16, tokens/s | Capture, s | Whole invocation, s |
|---|---:|---:|---:|---:|
| Previous graph | 214.55 | 219.42 | 2.91 | 221.20 |
| Known training-position bound | 216.89 | 221.78 | 2.89 | 219.13 |
| Position bound and fused relative bias | 219.58 | 224.74 | 2.98 | 217.19 |

The earlier graph control was recorded on the same machine during the preceding campaign. The two new runs were consecutive in this campaign. The invocation includes setup, the first two eager updates, state hashing and development evaluation. The fresh five-update eager comparison measured **217.98 → 221.17 tokens/s** over its three warm updates. Peak allocated memory for the fused graph was **68.42 GiB**. [Fresh eager comparison](kernel-audit/attention-tiles/train-relative.json) · [Position bound](kernel-audit/attention-tiles/graph-trim.json) · [Fused graph](kernel-audit/attention-tiles/graph-relative.json)

**Graph capture.** In the pinned Inkling implementation, a sequence of length L with the KV cache disabled has relative distance q − k and maximum L − 1. The training graph now passes that bound to the relative-bias projection while capturing the fixed-shape update. It can trim the projection bank to the eager width without copying a scalar to the host. Calls with other position layouts continue to derive the width from their actual distances. [Trainer](../../inkling_train.py) · [Relative positions](../../inkling_relative.py)

**Relative bias and softmax.** The new CUDA kernel reads each query's bias directly by relative distance while combining the scaled score, mask and sink logit. Its backward writes the gradient in the original query-major projection layout. With 512 columns, reversing the column index modulo 512 visits every destination exactly once. Invalid distances write zero. This removes the intermediate reordered bias and its gradient. The measured update executed **48 fused forwards and 48 fused backwards**. Isolated forward and backward on the captured layer took **7.705 → 5.374 ms**, with matched outputs and all three input gradients. The code uses the existing path for other widths and for inference. All **41** GPU regression tests passed. The round-three checkpoint matched all **1,800,522** sampled inference logits across prefill and eight cached positions. [CUDA kernel](../../inkling_sink_rows.cu) · [Isolated measurements](kernel-audit/attention-tiles/relative-rows.json) · [Dispatch profile](kernel-audit/attention-tiles/update-components.json) · [Regression tests](kernel-audit/attention-tiles/regression.txt) · [Standalone checkpoint parity](kernel-audit/attention-tiles/standalone.json)

## Tiled matrix products

Seven BF16 Triton tile shapes were tested with the same captured layer-zero training inputs, FP32 accumulation, 24 query heads, eight KV heads, width 128 and nine alternating timing trials. With 64×64×64 tiles, the selected library products and softmax took 14.21 ms for forward and all five input gradients. Dense Triton took 11.47 ms and causal Triton took 9.40 ms. A fresh model capture reproduced the difference counts for every output and gradient. The causal run changed 865 of 6,291,456 BF16 output values against the selected implementation. A cuBLAS variant split queries into 256-row blocks. It reproduced the captured outputs and gradients and took 19.99 ms versus its 16.10 ms control. [Triton comparison](kernel-audit/attention-tiles/64-64-64.json) · [Independent capture](kernel-audit/attention-tiles/fresh-capture.json) · [cuBLAS splits](kernel-audit/attention-tiles/cublas.json)

In the five-update full trainer the dense and causal Triton variants ran at **221.17** and **221.71 tokens/s**. They produced the same losses, optimizer and adapters, RNG and development outputs as each other. Against the cuBLAS control, they changed the first update loss. Development next-token loss changed by -0.00054 nats/target, with a paired 95% document-bootstrap interval of [-0.00524, +0.00412], and prompt accuracy changed from 6/8 to 5/8. This development comparison used 30 documents and 15,360 targets. Tiled products remain available through the experimental benchmark entry point. The selected training configuration uses the fused relative-bias kernel and cuBLAS products. [Dense and causal replay](kernel-audit/attention-tiles/causal-against-dense.json) · [Development and dispatch counts](kernel-audit/attention-tiles/dev.json) · [Triton's causal attention tutorial](https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html) · [NVIDIA cuBLAS reproducibility](https://docs.nvidia.com/cuda/cublas/#results-reproducibility)

## Saved tensors and remaining work

A separate instrumented update found 54.30 GiB across 7,010 live saved CUDA tensor references just before backward. Deduplicating their storage addresses gave 36.40 GiB, including 0.76 GiB in registered parameter and buffer storage. The following values count logical bytes exposed to autograd for each unpack. A kernel can read only part of a tensor and several views can share storage. Hardware memory traffic requires a different measurement.

| Owner at save time | Logical saved GiB | Logical unpacked GiB |
|---|---:|---:|
| Inkling2LoopMessageGate | 13.66 | 13.66 |
| InklingExperts | 13.40 | 13.40 |
| Inkling2LoopSlidingAttention | 13.39 | 13.39 |
| Inkling2LoopRMSNorm | 5.35 | 5.35 |
| Inkling2LoopBlockAttentionResidual | 3.35 | 3.35 |

The largest groups in this inventory give concrete shapes for testing recomputation, selective saves and fusion. Their impact must be measured across complete updates. The matrix-product experiment's isolated timing gain produced only 1.7% higher trainer throughput. [Saved tensors by owner, shape and dtype](kernel-audit/attention-tiles/saved-tensors.json) · [Full-update profile](kernel-audit/attention-tiles/update-components.json)

## Reproduction

Use the pinned environment and local checkpoints in [INKLING.md](../../INKLING.md). Build with `bash build.sh` and the existing grouped CUTLASS build. BASE is the initial packed checkpoint, ADAPTERS the round-one resume snapshot, FINAL the round-three standalone checkpoint, and DATA the prepared split directory. Use fresh output directories for each invocation.

```bash
source results/inkling/kernel-audit/grouped-scale/selected.env
bench=(bench --model "$BASE" --data "$DATA" --microbatch 4 --loss-chunk-rows 256 --verify-bench-state --bench-dev)
python inkling_train.py "${bench[@]}" --steps 5 --out "$OUT/control"
python inkling_causal_bench.py causal "${bench[@]}" --steps 5 --out "$OUT/causal"
python inkling_causal_bench.py dense "${bench[@]}" --steps 5 --out "$OUT/dense"
python inkling_train.py "${bench[@]}" --cuda-graph --steps 16 --out "$OUT/bounded"
source results/inkling/kernel-audit/attention-tiles/selected.env
python inkling_train.py "${bench[@]}" --cuda-graph --steps 16 --out "$OUT/fused"
python inkling_timings.py training "$OUT/bounded" "$OUT/fused" --verify-replay --out "$OUT/compare.json"
python inkling_causal_probe.py --model "$BASE" --adapters "$ADAPTERS" --data "$DATA" --tile 64 64 64 --out "$OUT/tiles.json"
python inkling_causal_probe.py --model "$BASE" --adapters "$ADAPTERS" --data "$DATA" --cublas-blocks --out "$OUT/cublas.json"
python inkling_causal_probe.py --model "$BASE" --adapters "$ADAPTERS" --data "$DATA" --relative-sink --repeats 15 --out "$OUT/relative.json"
python inkling_decode_compare.py --feature relative-sink --model "$FINAL" --data "$DATA" --parity-only --out "$OUT/inference.json"
python inkling_profile.py update --model "$BASE" --data "$DATA" --out "$OUT/profile" --checkpoint-every 0 --loss-chunk-rows 256 --projection-phases
python inkling_profile.py update --model "$BASE" --data "$DATA" --out "$OUT/storage" --checkpoint-every 0 --loss-chunk-rows 256 --saved-tensors
```

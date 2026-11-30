# Native NVFP4 grouped expert epilogue and activation packing

The fixed-three-pass Inkling trainer reached **234.57 predicted tokens/s** on RTX Spark N1X under ARM64 WSL2, versus 227.11 in the fresh matched control. Each update predicted 2,048 tokens. This is **3.72×** the original 63.03 tokens/s. The fivefold target is 315.15 tokens/s and requires another **2.23 s** per update. All 16 losses, final adapter and optimizer digests, CUDA RNG, development document scores, prompt records and sampled logits matched for the selected configuration. [Per-update times, state and quality](kernel-audit/grouped-gain/graph-steps.json) · [Fused versus previous](kernel-audit/grouped-gain/graph.json) · [Register packing versus fused](kernel-audit/grouped-gain/register-graph.json)

| Configuration | Replay, updates 4–16, tokens/s | Including capture, updates 3–16, tokens/s | All updates, tokens/s | Full invocation, s |
|---|---:|---:|---:|---:|
| Previous configuration | 227.11 | 222.06 | 214.59 | 214.92 |
| Fused grouped row gain | 232.39 | 227.28 | 219.92 | 210.81 |
| Fused gain and register packing | 234.57 | 228.60 | 220.76 | 209.25 |

The 16-update measurements used fresh processes in fused, previous, then register-packing order. The selected configuration finished sooner on 13 of the 13 paired replay updates. The median saving was 0.284 s per update. Peak PyTorch allocation was 68.42 GiB in the control and 68.42 GiB in the selected run. Full invocation includes model setup, hashing and development evaluation. In the initial eager runs, updates 3–5 measured **221.85 → 227.86 tokens/s** for epilogue fusion and **228.87** with register packing. Final shared libraries were rebuilt from source. A second five-update run on those binaries reproduced all checked state and development outputs. [Eager](kernel-audit/grouped-gain/eager.json) · [Register packing](kernel-audit/grouped-gain/register-eager.json) · [Fresh build and rerun](kernel-audit/grouped-gain/rebuilt-eager.json)

## What changed in the expert products

Each expert has its own weight scale, and each routed token has a different activation gain. Previously the grouped matrix multiply applied the expert scale and wrote BF16 to global memory. A second kernel read that matrix, multiplied by each row's gain in FP32 and rounded to BF16 again. The SM121a CUTLASS epilogue now performs both operations before storing the result. The intermediate BF16 conversion preserves the original rounding point. The descriptor kernel sets a pointer to the first activation gain in each expert's contiguous row interval. Scalar alignment permits arbitrary expert boundaries and empty experts. The compiled kernel contains native `OMMA.SF` E2M1 instructions. [Kernel](../../inkling_grouped.cu) · [Compiled instruction evidence](kernel-audit/grouped-gain/native-instructions.txt) · [NVIDIA CUTLASS epilogue broadcasts](https://docs.nvidia.com/cutlass/latest/media/docs/operators/tutorials/001_gemm_with_fused_epilogue.html)

In the measured update, the separate **192 grouped row-scale calls** disappeared. The 96 forward grouped products took 0.477 s, versus 0.548 s in the preceding configuration's profile. The 96 input-gradient products took 0.476 versus 0.572 s. Both include packing and wrapper dispatch. The traced expert matrices accounted for **23.62 GiB** of logical BF16 reads and writes removed per update. Cache reuse determines how much of this traffic would have reached DRAM. The remaining 587 row-scale calls belonged to dense projections. These stream intervals do not measure hardware FP4 utilization. [Shape counts and byte calculation](kernel-audit/grouped-gain/trace-traffic.json) · [Updated projection profile](kernel-audit/grouped-gain/update-components.json) · [Previous projection profile](kernel-audit/message-projection/projection-detail.json)

The optional register packer assigns one 16-value block to a worker. Two aligned 128-bit loads bring the BF16 values into registers. A warp reduction finds the row maximum, and each worker retains its block while testing both E4M3 scales. It writes the eight packed E2M1 bytes together. Unaligned input, widths over 4,096, and eight-way routed packing use the prior implementation. Both paths call the same scale-selection code. Disassembly shows two 128-bit global loads and one 64-bit payload store in each of the four worker-count specializations. [CUDA implementation](../../inkling_token_block.cu) · [Shared quantizer](../../inkling_pack.cuh) · [Compiled load and store widths](kernel-audit/grouped-gain/register-instructions.txt) · [NVIDIA vectorized memory access](https://developer.nvidia.com/blog/cuda-pro-tip-increase-performance-with-vectorized-memory-access/)

### Captured first expert layer

The probe reran the actual first expert layer with its training activations, route, checkpoint weights and a seeded output cotangent. Across the four directions, every BF16 result bit matched across epilogues. The two packers produced identical payload, block-scale and outer-gain bytes for all four inputs. Each time is the median of nine alternating CUDA-event trials. Product and pack-only timings come from separate experiments. [Product operands and timings](kernel-audit/grouped-gain/operands.json) · [Packing timings](kernel-audit/grouped-gain/register-operands.json)

| Projection | Previous product, ms | Fused product, ms | Previous packing, ms | Register packing, ms |
|---|---:|---:|---:|---:|
| up forward | 6.23 | 3.92 | 0.90 | 0.87 |
| down forward | 4.72 | 3.57 | 0.24 | 0.24 |
| down dx | 4.23 | 2.67 | 0.89 | 0.85 |
| up dx | 6.82 | 4.83 | 0.91 | 0.88 |

## Remaining update costs

With the fused epilogue, the separately instrumented eager update spent 3.72 s in forward, 0.18 s computing the objective, 5.14 s in backward and 0.05 s in the optimizer. Grouped base-product wrappers consumed 0.95 s of those intervals. Even removing their entire measured duration would leave about 8.14 s in this eager profile. A fivefold gain needs a 6.50 s update. Other targets include sliding attention (0.84 s in forward), residual attention and the four-tap static convolution (0.33 s in forward). The subtraction is a bound for this instrumented workload. The graph measurements above are the speed results.

## Standalone checkpoint and inference

The existing round-three checkpoint kept all 693 packed NVFP4 text masters. Its held-out results and three training rounds are in [RESULTS.md](RESULTS.md). For this change, two 16-token request shapes were tested after rebuilding. Forced continuations compared prefill logits and eight cached positions on the same weights, with every sampled logit identical. Each latency below is the median of two warmed trials per configuration in alternating order. These short runs characterize the selected kernels. Earlier results cover 128 generated tokens. [Batch one, 512-token prompt](kernel-audit/grouped-gain/inference-b1-s512.json) · [Batch two, 2,048-token prompt](kernel-audit/grouped-gain/inference-b2-s2048.json)

| Batch × prompt and configuration | First token, s | Prefill, tokens/s | Cached decode, tokens/s | Request, s |
|---|---:|---:|---:|---:|
| 1 × 512, previous | 0.91 | 562.08 | 3.00 | 5.92 |
| 1 × 512, selected | 0.93 | 550.47 | 3.19 | 5.64 |
| 2 × 2048, previous | 7.99 | 512.91 | 5.00 | 13.99 |
| 2 × 2048, selected | 7.77 | 527.46 | 4.98 | 13.79 |

There were **44 passing GPU regression tests** on the rebuilt binaries. Fresh-process resume reproduced 288 reduced-width adapter tensors and matched the optimizer, RNG and next update. The small ragged test covers empty experts, singletons, 127/129-token boundaries and both input-scale layouts. [Tests](kernel-audit/grouped-gain/final-regression.txt) · [Resume with fused epilogue](kernel-audit/grouped-gain/resume.json) · [Resume with register packing](kernel-audit/grouped-gain/register-resume.json) · [Build hashes](kernel-audit/grouped-gain/final-build.txt)

## Reproduction

Use the pinned runtime, data and weights in [INKLING.md](../../INKLING.md). BASE names the local untrained packed checkpoint and FINAL the local adapter-free round-three checkpoint. Use fresh output directories.

```bash
bash build.sh
INKLING_BUILD_GROUPED_VARIANTS=1 bash build_cutlass.sh
source results/inkling/kernel-audit/message-projection/selected.env
bench=(bench --model "$BASE" --data "$DATA" --steps 16 --cuda-graph --microbatch 4 --loss-chunk-rows 256 --verify-bench-state --bench-dev)
INKLING_REGISTER_PACK=0 python inkling_train.py "${bench[@]}" --out "$OUT/control"
INKLING_GROUPED_KERNEL=row-gain INKLING_REGISTER_PACK=0 python inkling_train.py "${bench[@]}" --out "$OUT/fused"
INKLING_GROUPED_KERNEL=row-gain INKLING_REGISTER_PACK=1 python inkling_train.py "${bench[@]}" --out "$OUT/register"
python inkling_timings.py training "$OUT/control" "$OUT/fused" --verify-replay --out "$OUT/fused.json"
python inkling_grouped_gain_probe.py --model "$BASE" --data "$DATA" --out "$OUT/operands.json"
python inkling_grouped_gain_probe.py --model "$BASE" --data "$DATA" --packing --out "$OUT/packing.json"
source results/inkling/kernel-audit/grouped-gain/selected.env
python inkling_decode_compare.py --feature grouped-row-gain --model "$FINAL" --data "$DATA" --batch 2 --prompt-tokens 2048 --new-tokens 16 --repeats 2 --out "$OUT/inference.json"
```

# Inkling expert routing, vocabulary loss and checkpoint I/O on N1X

The combined configuration reached **186.82 predicted tokens/s**. A fresh process repeated **185.94**, compared with **173.65** for the matched control. The repeat is **2.95×** the original 63.03 baseline. Reaching 315.15 requires another **1.69×**, or 4.52 s less per 2,048-position update. Both runs matched the five update losses, final adapter/optimizer digest, CUDA RNG, all 30 development documents (15,360 predictions), eight prompt records and sampled logits. The latest stage used the existing packed checkpoint and the development split. The [original 128-update rounds, final held-out quality and full inference grid](RESULTS.md) remain the evidence for training over three rounds.

## Matched five-update trials

| Change from control | Predicted tokens/s | Peak allocated GiB | Dev nats/token | Exact replay |
| --- | ---: | ---: | ---: | --- |
| Previous exact configuration | 173.65 | 73.26 | 1.922669 | Yes |
| Fused cuBLAS pointer construction | 175.53 | 73.26 | 1.922669 | Yes |
| Fused pointers and shared tile boundaries | 175.56 | 73.26 | 1.922669 | Yes |
| Message normalization and gate derivative | 174.94 | 73.47 | 1.927065 | No |
| Gate derivative only | 174.19 | 73.47 | 1.922669 | Yes |
| Ordered routing gradient | 176.88 | 73.26 | 1.922669 | Yes |
| Quantize each routed input once | 173.66 | 73.26 | 1.922669 | Yes |
| Fused head derivative with checkpoint replay | 176.32 | 73.17 | 1.922669 | Yes |
| Retain FP32 head intermediates | 180.24 | 75.84 | 1.922669 | Yes |
| Save BF16 head output and row statistics | 183.41 | 73.64 | 1.922669 | Yes |
| Grouped NVFP4 pingpong schedule | 173.56 | 73.26 | 1.922669 | Yes |
| Combined candidate | 186.82 | 73.64 | 1.922669 | Yes |
| Selected configuration, independent repeat | 185.94 | 73.64 | 1.922669 | Yes |

Each trial starts from the same model, rank-16 adapters, seed and documents. Rates use updates 3–5. Update 2 carries native projection tracing. The single-factor head trials overlapped a CPU-only CUDA compilation for part of the sweep. Compilation finished before timing the combined configuration and independent repeat. The five-update process including setup, hashing and development evaluation took 130.09 s for the control and 123.35 s for the repeat. The per-run records include warm-step distributions, read bytes, host RSS and model setup. Exact candidates needed a single-factor gain above 0.5% to enter the combined trial. A third independent repeat would better resolve sub-percent differences. [All settings, timings, hashes and paired document intervals](kernel-audit/expert-traffic/training.json) · [Control versus independent repeat](kernel-audit/expert-traffic/control-repeat.json)

## What changed in the kernels

- **Sparse experts.** One GPU kernel builds three device pointer arrays for the BF16 cuBLAS contractions. Another computes each expert's tile boundaries and builds the two row maps shared across up and down projections. A partial tile's weight gradient reads zero-padded rows at the expert boundary. One host read for the trimmed tile count remains per routed layer call. [Pointer implementation](../../inkling_pointer.py) · [NVIDIA cuBLAS batched GEMM](https://docs.nvidia.com/cuda/cublas/index.html#cublasgemmbatchedex)
- **Router backward.** One 128-thread CUDA block writes the sorted BF16 value gradient and the routing-weight gradient for one assignment. At width 2,304 it follows the pinned ATen FP32 reduction order. The previous path wrote a 144 MiB FP32 product tensor per 2,048-token layer call. The physical allocation can be reused between layers. Measured combine forward plus backward on a seeded routing probe changed from 7.36 → 3.22 ms. [CUDA kernel](../../inkling_route_grad.cu) · [GPU probe with individual samples](kernel-audit/expert-traffic/pointer-probe.json)
- **Vocabulary head.** The compact path saves the original BF16 logits, maximum and log-sum per row. A lookup table indexed by the 65,536 BF16 patterns preserves the pinned softcap and its derivative. The backward kernel reconstructs each log probability and applies both sparse-label and softcap gradients in one pass. It keeps the native projection's existing input-gradient rule. Apple's Cut Cross-Entropy motivated measuring vocabulary traffic. This implementation still materializes a vocabulary chunk in forward. [Head implementation](../../inkling_head_loss.py) · [Apple Cut Cross-Entropy](https://github.com/apple/ml-cross-entropy) · [Pinned PyTorch log-softmax](https://github.com/pytorch/pytorch/blob/70d99e998b4955e0049d13a98d77ae1b14db1f45/aten/src/ATen/native/cuda/SoftMax.cu)
- **Activation packing and grouped GEMM.** Packing one input and scattering its bytes to eight expert slots reproduced payloads, scales and gains. Isolated pack time excluding the input gather changed from 0.54 → 0.28 ms. Whole-step speed stayed within 0.02 tokens/s of control. CUTLASS cooperative and pingpong both passed the real BF16-output projection test. On the full model they delivered 173.65 and 173.56 tokens/s. CUTLASS 4.3.5 rejected a 64×128×128 instantiation during compilation because its TMA tile and shared-memory layout were incompatible. Disassembly of both working binaries shows native E2M1 block-scaled MMA. Both use 168 registers for the grouped GEMM kernel. [Build diagnostics and SASS](kernel-audit/expert-traffic/build.json) [NVIDIA grouped NVFP4 example](https://github.com/NVIDIA/cutlass/blob/v4.3.5/examples/79_blackwell_geforce_gemm/79d_blackwell_geforce_nvfp4_grouped_gemm.cu) · [Local grouped kernel](../../inkling_grouped.cu)
- **Message gates.** The normalization variant passed its small gradient test and changed the second full update. Development loss rose by 0.004395 nats/token and the optimizer digest changed. The simpler gate derivative reproduced the control. [Exact mismatch report](kernel-audit/expert-traffic/divergent-replay.json) · [Pinned PyTorch tanh backward](https://github.com/pytorch/pytorch/blob/70d99e998b4955e0049d13a98d77ae1b14db1f45/aten/src/ATen/native/cuda/BinaryMiscBackwardOpsKernels.cu)

## Remaining kernel work

The measured backward nodes attributed 1.97 s to routed experts, 1.26 s to sliding attention and 0.84 s to message gates. Their forward module intervals were 1.27, 1.11 and 0.65 s respectively. The 192 expert adapter weight-gradient calls took 0.630 s, compared with 0.023 s to create pointer metadata in 384 calls. The next expert experiment should reduce the writes and rereads of FP32 per-tile weight-gradient partials while keeping their accumulation order. Removing all pointer metadata time would save about 0.2% of the whole update. The gate path warrants measuring each FP32 branch projection, normalization and cast before choosing a fusion boundary. [Gradient attribution by module](kernel-audit/expert-traffic/backward-nodes.json) · [Full component and projection timings](kernel-audit/expert-traffic/update-components.json)

Sharing K/V reads while preserving each query head's BF16 gradient reduced the isolated attention time by 18%. With `INKLING_FUSED_SINK=ordered-kv` integrated into training, full-model speed was **186.20 and 186.77 predicted tokens/s** versus 185.94 in the preceding repeat. Peak allocated memory dropped from 73.64 to **73.01 GiB**. Both runs exactly reproduced five update losses, the adapter/optimizer and RNG digests, all document losses, prompt outputs and sampled logits. The two preceding runs ranged from 185.94 to 186.82 tokens/s, so the isolated speedup does not establish a whole-update throughput improvement of the same size. Use the optional path for memory headroom on the measured 24-query-head, eight-KV-head, 512-position sliding-attention shape. It runs only during gradient-enabled training. [First full replay](kernel-audit/expert-traffic/kv-training.json) · [Independent repeat](kernel-audit/expert-traffic/kv-repeat.json) · [Integrated component profile](kernel-audit/expert-traffic/kv-update.json) · [Gradient regression](kernel-audit/expert-traffic/kv-regression.txt)

## Training, inference and infrastructure

The selected update spent 4.45 s in backbone forward, 0.18 s in head/loss forward, 6.40 s in backward and 0.053 s in AdamW under instrumentation. The largest measured backward node totals were TiledProjectionBackward 1.02 s, MulBackward0 0.78 s, GroupedBaseBackward 0.61 s, BmmBackward0 0.54 s, ToCopyBackward0 0.47 s. Nested event intervals can overlap, and tracing runs separately from throughput measurements. The 5× target allows 6.50 s for the whole update. Prioritize the 96 tiled expert LoRA backward calls and the sliding-attention path, including key/value and learned-bias gradients. Even eliminating the measured optimizer interval would recover less than one percent. The SM121a trace counts native FP4 kernels and wrapper times. Hardware-counter occupancy, DRAM traffic and achieved percentage of the sparse theoretical peak remain unmeasured. [Component profile](kernel-audit/expert-traffic/update-components.json) · [Backward nodes](kernel-audit/expert-traffic/backward-nodes.json) · [Native launch timings](kernel-audit/expert-traffic/native.json) · [Projection trace](kernel-audit/expert-traffic/trace.json)

The layer-zero trained-input attention probe used the same Q, K, V, learned per-query sink and relative bias. The ordered control took 18.63 ms, all six tensors exact. Reshaping query heads to share K/V took 17.23 ms, differences in key, value. Retaining per-head BF16 gradient products before summing across shared heads took 15.19 ms, all six tensors exact. These are isolated attention forward/backward measurements. [Trial distributions and gradient deltas](kernel-audit/expert-traffic/kv-layout.json) · [Grouped-query attention paper](https://arxiv.org/abs/2305.13245)

Both the live round-one adapters and standalone round-three checkpoint reproduced all 1,800,522 compared logits across prefill and eight cached positions. At batch one and 512 prompt tokens plus 32 generated tokens, three alternating trials per setting gave median prefill 516.8 → 511.2 tokens/s, decode 3.061 → 3.072 tokens/s and request time 11.09 → 11.08 s. The selected routing and head gradients apply during training. A merged checkpoint has no LoRA adapters. Small inference differences therefore include run variability. [Live-adapter parity](kernel-audit/expert-traffic/parity.json) · [Standalone decode](kernel-audit/expert-traffic/decode.json) · [Fresh-process resume](kernel-audit/expert-traffic/resume.json) · [GPU unit tests](kernel-audit/expert-traffic/regression.txt) · [Inkling and Granite regressions](kernel-audit/expert-traffic/compatibility.json)

Two cold-hinted/warm pairs per loader used the same round-three shards, mapped loading and an ABBA order. Linux's read-ahead hint queued up to the first 64 MiB of the next shard in 2 MiB ranges. Both loaders reproduced the sentinel-logit digest. Demand paging finished faster in both cold and both warm pairs, so leave the hint disabled on this machine. The CLI now compares final state, individual development records and sampled logits alongside throughput with `--verify-replay`. [Per-process loader timings, digest, RSS and file reads](kernel-audit/expert-traffic/load.json) · [Linux file-advice semantics](https://man7.org/linux/man-pages/man2/posix_fadvise.2.html)

| Mapped loader | Cold-hinted load, s | Warm load, s |
| --- | ---: | ---: |
| Demand paging | 5.66, 5.67 | 5.61, 5.86 |
| Prefetch next shard | 6.78, 6.65 | 6.30, 6.27 |

## Reproduce

Use the [pinned environment, dataset and local checkpoints](../../INKLING.md). Build native libraries using `bash build.sh` and `INKLING_BUILD_GROUPED_VARIANTS=1 bash build_cutlass.sh` with `CUTLASS_DIR` pointing to v4.3.5. In the following commands, use fresh output directories. BASE is the untrained packed model, FINAL the standalone third round, and ADAPTERS the round-one resume file.

```bash
export NVFP4_BACKEND=hybrid CUBLAS_WORKSPACE_CONFIG=:4096:8 INKLING_CUDA_BUDGET_GIB=84
export INKLING_GROUPED_EXPERTS=1 INKLING_TILED_ADAPTER=pointer-grad INKLING_FUSED_SWIGLU=lookup-scalar
export INKLING_GROUPED_KERNEL=cooperative INKLING_PACK_ROUTED_INPUT=0 INKLING_HEAD_LOSS=0
export INKLING_FUSED_COMBINE=ordered INKLING_SHORT_CONV_DX=1 INKLING_FUSED_ROW_SCALE=1
export INKLING_COMPACT_EXPERT_ACTIVATION=1 INKLING_NATIVE_TRANSPOSE=1 INKLING_FUSED_RMS=ordered-edges
export INKLING_FUSED_SINK=ordered INKLING_RELATIVE_BIAS=trim INKLING_JOINED_RESIDUAL=direct INKLING_MESSAGE_MIX=0
bench() {
  python inkling_train.py bench --model "$BASE" --data "$DATA" --out "$OUT/$1" \
    --steps 5 --verify-bench-state --bench-dev --microbatch 4 --loss-chunk-rows 256
}
bench control
export INKLING_TILED_ADAPTER=pointer-layout
export INKLING_FUSED_COMBINE=ordered-dx
export INKLING_PACK_ROUTED_INPUT=0
export INKLING_HEAD_LOSS=compact
export INKLING_GROUPED_KERNEL=cooperative
export INKLING_MESSAGE_MIX=0
bench combined
bench repeat
INKLING_FUSED_SINK=ordered-kv bench shared-kv
python inkling_timings.py training "$OUT/control" "$OUT/repeat" --verify-replay --out "$OUT/comparison.json"
python inkling_decode_compare.py --model "$BASE" --adapters "$ADAPTERS" --data "$DATA" --feature expert-recipe --parity-only --out "$OUT/parity.json"
python inkling_decode_compare.py --model "$FINAL" --data "$DATA" --feature expert-recipe --prompt-tokens 512 --new-tokens 32 --repeats 3 --out "$OUT/decode.json"
python inkling_profile.py update --model "$BASE" --data "$DATA" --out "$OUT/profile" --checkpoint-every 0 --loss-chunk-rows 256 --projection-phases
python inkling_attention_probe.py --model "$BASE" --adapters "$ADAPTERS" --data "$DATA" --kv-layout --out "$OUT/kv.json"
python inkling_batched_pointer_probe.py --out "$OUT/pointers.json"
for mode in 0 1; do
  INKLING_MMAP_LOAD=1 INKLING_PREFETCH_SHARD=$mode python inkling_infra.py --packed --model "$FINAL" --out "$OUT/io-$mode"
done
```

# Inkling expert gradients and attention on RTX Spark N1X

The fixed three-pass model reached **201.41 predicted tokens/s**, with **200.82** in an independent process. The matched control reached **187.41**. Peak PyTorch allocation fell from **73.01 to 69.11 GiB**. The repeat is **3.19×** the original 63.03 tokens/s. The 5× target of 315.15 requires another **1.57×**, or about **3.7 s per 2,048-position update**. These runs used an N1X under ARM64 WSL2. A direct DGX Spark GB10 run is still outstanding. [Full replay records](kernel-audit/expert-wgrad/training.json) · [Independent repeat](kernel-audit/expert-wgrad/confirm.json)

## Matched training and quality

Each process began with the same packed model, seeded rank-16 adapters, optimizer and documents. Rates use elapsed time for updates 3–5. Update 2 carried native projection tracing. Exact replay covers all five losses, the final adapters and optimizer, CUDA RNG, all 30 development documents (15,360 targets), eight prompt records and sampled logits. Small differences between single trials include run variability. [Run settings, warm-step distributions and paired document intervals](kernel-audit/expert-wgrad/training.json)

| Change | Predicted tokens/s | Peak allocated GiB | Dev nats/token | Exact replay |
|---|---:|---:|---:|---|
| Previous configuration | 187.41 | 73.01 | 1.922669 | Yes |
| Gather sorted input directly as BF16 | 187.92 | 73.00 | 1.922669 | Yes |
| Streamed tensor-core adapter weight gradient | 194.63 | 73.01 | 1.925324 | No |
| Ordered CUDA adapter weight gradient | 193.94 | 73.01 | 1.922669 | Yes |
| Ordered gradient and BF16 gather | 195.31 | 73.00 | 1.922669 | Yes |
| Add original-stride message gates | 197.64 | 71.32 | 1.922669 | Yes |
| Add compact sliding attention to ordered gradient and gather | 197.37 | 70.80 | 1.922669 | Yes |
| Combine all four exact changes | 201.41 | 69.11 | 1.922669 | Yes |
| Combined configuration, fresh repeat | 200.82 | 69.11 | 1.922669 | Yes |

A longer, fresh pair ran **16 updates (32,768 predicted positions)** per configuration. Across the final 14 updates the control delivered **189.52** and the selected kernels **204.61 predicted tokens/s** (+8.0%). The selected rate is **3.25×** the original baseline. Reaching 315.15 tokens/s from this longer run requires another 1.54×, taking 2,048 positions from 10.01 s to 6.50 s. Peak allocation stayed at 69.11 GiB and p95 update time fell from 10.92 to 10.10 s. Both runs produced the same 16 update losses, final adapter and optimizer state, CUDA RNG, development document losses (1.838334 nats/target), prompt records and sampled logits. [Longer replay comparison](kernel-audit/expert-wgrad/sustained.json) · [Individual update timings and losses](kernel-audit/expert-wgrad/sustained-steps.json)

The tensor-core candidate changed the second update and the final training state. Its paired development loss difference was +0.002655 nats/target (95% document bootstrap interval −0.001166 to +0.006315). The interval includes zero. Its failure to reproduce the training trajectory excluded it from the selected configuration. On the earlier three complete 128-update rounds, the standalone packed checkpoint scored 1.75759 held-out nats/token versus 1.97408 before training and 1.90349 for the official release. It answered 4/8 prompts correctly versus 5/8 for the release. This audit used development data and five-update replays. [Tensor-core comparison](kernel-audit/expert-wgrad/stream.json) · [Original training rounds and held-out quality](RESULTS.md)

## Kernel findings and related work

- **Expert LoRA gradients.** The previous path padded the wide input, constructed cuBLAS pointer arrays, wrote a matrix per 128-row tile, and reduced those matrices by expert. The new CUDA kernel stages BF16 inputs in shared memory, accumulates products in row order in FP32, adds tile partials in order and writes one BF16 result per element. It handles empty experts and partial tiles. On a recorded 16,384-assignment histogram we tested 18 tensor-core geometries and six ordered CUDA configurations across widths 1,152 and 2,304 in both matrix orientations. Sequential FP32 accumulation reproduced all 8,192 sampled cuBLAS partials per case. Pairing the first and second halves or splitting even and odd rows both changed thousands of samples. The base projection continues to use block-scaled FP4. The adapter gradient uses BF16 operands. LoRAFusion's memory-traffic analysis and MegaBlocks' treatment of irregular experts motivate measuring the complete gather, multiply and reduction on real routing counts. [Ordered CUDA kernel](../../inkling_wgrad.cu) · [Microbenchmark, arithmetic comparisons and individual timings](kernel-audit/expert-wgrad/weight-gradients.json) · [LoRAFusion](https://arxiv.org/abs/2510.00206) · [MegaBlocks](https://arxiv.org/abs/2211.15841)
- **Expert input and message gates.** The gather writes sorted BF16 inputs directly. Its backward uses the saved inverse permutation to sum the eight contributions in the control's order. The new message gate reads the original tensor strides and recomputes the pinned tanh derivative. The gate alone reduced peak allocation by 1.68 GiB relative to ordered gradients plus gather. [Gather implementation](../../inkling_combine.py) · [Message gates](../../inkling_message.py) · [Gate trial](kernel-audit/expert-wgrad/gate.json)
- **Sliding attention.** One CUDA warp processes each 512-key row plus its learned sink. Forward keeps BF16 scores and three FP32 row statistics for backward. It preserves the model's rounding around scaling, relative bias, masking and conversion. The landing point still materializes the BF16 score matrix. FlashAttention motivates recomputing intermediates, and FlashAttention-2 discusses splitting work across warps. Further fusion would have to preserve Inkling's learned bias and sink gradients as well as the grouped-query head accumulation. [CUDA implementation](../../inkling_sink_rows.cu) · [Pinned PyTorch warp softmax](https://github.com/pytorch/pytorch/blob/70d99e998b4955e0049d13a98d77ae1b14db1f45/aten/src/ATen/native/cuda/PersistentSoftmax.cuh) · [FlashAttention](https://arxiv.org/abs/2205.14135) · [FlashAttention-2](https://arxiv.org/abs/2307.08691)
- **Native FP4 coverage.** One traced update issued 579 ordinary SM121a CUTLASS calls, 192 grouped calls and eight wide grouped projections. Grouped CUTLASS submitted 25.05 trillion operations in 0.785 s of wrapper stream intervals. Those intervals include dispatch and scale preparation and use submitted dimensions. They do not measure hardware utilization against the advertised theoretical peak. Both the dense and grouped FP4 paths already have disassembly evidence. The selected gradient kernel uses 56 registers per thread and 11,264 bytes of shared memory per block. Hardware occupancy and DRAM bandwidth remain unmeasured. [Compiled binary hashes and resources](kernel-audit/expert-wgrad/native-build.txt). [Projection trace](kernel-audit/expert-wgrad/trace.json) · [Native wrapper totals](kernel-audit/expert-wgrad/native.json) · [Existing schedule and SASS comparison](kernel-audit/expert-traffic/build.json) · [NVIDIA grouped NVFP4 example](https://github.com/NVIDIA/cutlass/blob/v4.3.5/examples/79_blackwell_geforce_gemm/79d_blackwell_geforce_nvfp4_grouped_gemm.cu)

## Where the update still spends time

The profiled update spent 4.275 s in backbone forward, 0.185 s in the head and loss, 5.861 s in backward and 0.053 s in AdamW. The previous expert weight-gradient wrapper took 0.605 s for 192 calls. The ordered kernel took 0.180 s for the same 192 calls in this profile. In the isolated probe, width 1,152 fell from 1.67–1.72 ms to 0.25 ms and width 2,304 fell from 3.20–3.39 ms to 0.75 ms. Microbenchmark speedups include the eliminated intermediate allocations and reduction. Profiling runs separately from the throughput trials. Inclusive stream intervals may overlap. [New component profile](kernel-audit/expert-wgrad/update-components.json) · [Previous component profile](kernel-audit/expert-traffic/kv-update.json) · [Kernel samples](kernel-audit/expert-wgrad/weight-gradients.json)

| Family | Forward module, s | Backward nodes attributed to module, s | Next measurement |
|---|---:|---:|---|
| Routed experts | 1.287 | 1.416 | Time input-scale rearrangement, grouped GEMM and output scaling separately for the real expert counts. Test writing scales in CUTLASS layout during packing. |
| Sliding attention | 0.987 | 1.235 | Measure the reads and writes across score production, relative bias and the probability–value product. Test a tiled producer that preserves the BF16 rounding boundaries. |
| Message gates | 0.570 | 0.797 | Of the attributed backward time, 0.214 s is in multiply nodes. Test fusing the products that feed the two branches and compare each input gradient before full replay. |

The largest individual backward node totals were 0.638 s in elementwise multiplication, 0.587 s in tiled LoRA projection and 0.578 s in grouped base projection. The full update needs about 3.7 s of further savings. Removing the remaining 0.18 s of ordered adapter weight-gradient work would recover only a fraction of that gap. The routing, vocabulary, residual, normalization, short-convolution, transpose and load alternatives from earlier stages have their own measured controls. [Attributed backward-node timings](kernel-audit/expert-wgrad/backward-nodes.json) · [Kernel family audit index](KERNEL-AUDIT.md)

## Inference, resume and checkpoint I/O

The round-one live adapter and the standalone round-three model each exactly reproduced 1,800,522 logits across prefill and eight cached positions. With batch one, 512 prompt tokens and 32 generated tokens, three alternating trials per setting gave median prefill 519.3 → 520.7 tokens/s, time to first token 0.986 → 0.983 s, decode 3.182 → 3.098 tokens/s and total latency 10.75 → 10.99 s. The training switches provide no demonstrated decode speedup. The previous serving configuration remains the better measured choice for this workload. The five-update process, including setup and development evaluation, took 123.32 s for the control and 121.29 s for the independent repeat. [Live logits](kernel-audit/expert-wgrad/parity.json) · [Standalone logits and alternating inference samples](kernel-audit/expert-wgrad/decode.json)

A reduced-width, 24-layer, three-pass fresh-process continuation reproduced all 288 adapter tensors and the optimizer and RNG state at the next update. All 35 focused GPU tests passed, including empty-expert gradients, partial tiles, attention masks and writer-failure cleanup. The existing Granite native and routing tests and Inkling import, loop, cache and merge checks also ran. [Resume evidence](kernel-audit/expert-wgrad/resume.json) · [Focused GPU regressions](kernel-audit/expert-wgrad/regression.txt) · [Compatibility results](kernel-audit/expert-wgrad/compatibility.json)

A single writer thread overlapped the write of one packed shard with the device-to-host copy of the next shard. The main thread waited for the last writer before the atomic directory rename. We ran serial, pipelined, pipelined and serial saves in separate processes on the same WSL ext4 filesystem under the same memory policy. Every fresh-process verification compared all 30 shard dictionaries and 2,578 tensors byte for byte (14,664,618,804 bytes), matched the manifest and reproduced the sentinel logits.

| Checkpoint writer | Save samples, s | Median, s | Peak process RSS, GiB |
|---|---:|---:|---:|
| Serial | 23.22, 19.09 | 21.15 | 2.20, 2.14 |
| One writer with overlapped copy | 21.37, 14.50 | 17.94 | 2.90, 2.94 |

The optional `INKLING_PIPELINED_SAVE=1` path used an additional 0.75 GiB of median peak host RSS. The measured time includes device-to-host transfer, serialization and rename. The benchmark closes the files without an explicit fsync, so the results describe application-visible save latency with the filesystem page cache. Checkpoint saves occur at round boundaries. These seconds do not enter the steady-state training rate. PyTorch's asynchronous checkpoint recipe describes the same distinction between staging and disk writing. [Save and reload measurements](kernel-audit/expert-wgrad/save-results.json) · [Checkpoint benchmark](../../inkling_save_probe.py) · [PyTorch asynchronous checkpointing](https://docs.pytorch.org/tutorials/recipes/distributed_async_checkpoint_recipe.html)

## Reproduce

To use the selected training settings in a clean shell, source [selected.env](kernel-audit/expert-wgrad/selected.env) and pass `--microbatch 4 --loss-chunk-rows 256` to the trainer. Set `INKLING_PIPELINED_SAVE=1` separately for overlapped round-end writes.

Use the [pinned environment, tokenizer, data and checkpoints](../../INKLING.md). Run the following from the repository root with fresh output directories. BASE is the untrained packed checkpoint, ADAPTERS the round-one resume file, FINAL the standalone round-three checkpoint, and DATA the pinned local data directory. Keep OUT on the filesystem whose checkpoint writes you want to measure.

```bash
bash build.sh
INKLING_BUILD_GROUPED_VARIANTS=1 bash build_cutlass.sh
export NVFP4_BACKEND=hybrid CUBLAS_WORKSPACE_CONFIG=:4096:8 INKLING_CUDA_BUDGET_GIB=84
export INKLING_GROUPED_EXPERTS=1 INKLING_FUSED_SWIGLU=lookup-scalar INKLING_SHORT_CONV_DX=1
export INKLING_FUSED_ROW_SCALE=1 INKLING_COMPACT_EXPERT_ACTIVATION=1 INKLING_NATIVE_TRANSPOSE=1
export INKLING_FUSED_RMS=ordered-edges INKLING_RELATIVE_BIAS=trim INKLING_JOINED_RESIDUAL=direct
source results/inkling/kernel-audit/expert-traffic/selected.env
export INKLING_FUSED_SINK=ordered-kv INKLING_GATHER_INPUT=0
bench() {
  python inkling_train.py bench --model "$BASE" --data "$DATA" --out "$OUT/$1" \
    --steps "${2:-5}" --verify-bench-state --bench-dev --microbatch 4 --loss-chunk-rows 256
}
bench control
bench long-control 16
source results/inkling/kernel-audit/expert-wgrad/selected.env
bench joint
bench repeat
bench long-selected 16
python inkling_timings.py training "$OUT/long-control" "$OUT/long-selected" --verify-replay --out "$OUT/sustained.json"
python inkling_timings.py training "$OUT/control" "$OUT/repeat" --verify-replay --out "$OUT/comparison.json"
python inkling_wgrad_probe.py --out "$OUT/weight-gradients.json"
python inkling_decode_compare.py --feature wgrad-recipe --model "$BASE" --adapters "$ADAPTERS" --data "$DATA" --out "$OUT/parity.json" --parity-only
python inkling_decode_compare.py --feature wgrad-recipe --model "$FINAL" --data "$DATA" --out "$OUT/decode.json" --batch 1 --prompt-tokens 512 --new-tokens 32 --repeats 3
python inkling_profile.py update --model "$BASE" --data "$DATA" --out "$OUT/profile" --checkpoint-every 0 --loss-chunk-rows 256 --projection-phases
python inkling_profile.py backward --model "$BASE" --data "$DATA" --out "$OUT/profile" --checkpoint-every 0 --loss-chunk-rows 256
INKLING_MMAP_LOAD=1 python inkling_save_probe.py --model "$FINAL" --out "$OUT/save"
```

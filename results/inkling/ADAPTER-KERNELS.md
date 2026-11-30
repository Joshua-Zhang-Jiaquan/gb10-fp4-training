# Expert LoRA, attention and backward traffic on RTX Spark N1X

The fixed three-pass Inkling workload uses 4 × 512 predicted positions per optimizer update, rank-16 BF16 adapters and packed NVFP4 text masters. Native block-scaled FP4 covers the base projections. Expert adapters, normalization, routing, attention and AdamW also consume time. NVIDIA specifies DGX Spark GB10’s 1 PFLOP figure for FP4 with hardware sparsity. This N1X run uses dense FP4 matrices inside the selected experts, and the full step includes the other precisions. The fivefold target from the original 63.03 tokens/s measurement is 315.15 tokens/s, or 6.50 s per update. [Original measurements](KERNEL-AUDIT.md) · [Native instruction evidence](native-instructions.txt) · [NVIDIA DGX Spark specifications](https://www.nvidia.com/en-us/products/workstations/dgx-spark/)

## Full-model measurements

The fastest repeated configuration that reproduced the reference training state delivered **148.66 and 148.10 predicted tokens/s**. That is 2.35–2.36× the original baseline and about 11% above the fresh control. The fivefold target requires another 2.12×, or roughly 7.3 s less per update. [Winning native summary](kernel-audit/adapter-kernels/pointer-native.json) · [Winning projection trace](kernel-audit/adapter-kernels/pointer-trace.json)

| Full-model replay | Predicted tokens/s | Peak allocated GiB | Dev nats/token | Exact training state |
| --- | ---: | ---: | ---: | --- |
| Previous exact backend, fresh control | 133.60 | 72.84 | 1.92267 | Yes |
| Tensor Core rank expansion | 136.95 | 72.82 | 1.92730 | No |
| Ordered per-expert tile sum | 135.71 | 72.84 | 1.92267 | Yes |
| Tile sum + sink packing | 140.15 | 72.83 | 1.92267 | Yes |
| Sink + checkpoint from four states | 142.25 | 78.54 | 1.92267 | Yes |
| Serial rank expansion + four states | 144.21 | 78.54 | 1.92267 | Yes |
| Serial, independent repeat | 144.75 | 78.54 | 1.92267 | Yes |
| Fully device-scheduled adapter | 155.88 | 78.50 | 1.92737 | No |
| Serial + fused split-edge RMS | 144.13 | 78.54 | 1.92267 | Yes |
| Pointer-array forward | 147.03 | 78.54 | 1.92267 | Yes |
| Pointer-array forward and weight gradients | 148.66 | 78.53 | 1.92267 | Yes |
| Pointer-array forward and gradients, independent repeat | 148.10 | 78.53 | 1.92267 | Yes |

Each row starts from the same untrained packed model in a fresh process. Throughput is 6,144 targets divided by the total synchronized time for updates 3–5. Update 1 warms up and update 2 records projection calls. Exact training compares all five losses plus final adapter/optimizer and CUDA RNG hashes. Development compares 30 documents, 15,360 targets, sampled logits and eight scored prompts. The paired interval resamples whole documents 5,000 times. These short runs measure implementation changes. The published three-round checkpoint has its own held-out evaluation. [Settings, individual updates and development comparisons](kernel-audit/adapter-kernels/training.json) · [Three-round quality](RESULTS.md)

The complete five-update invocation, including setup, validation and state hashing, took 155.20 s for the fresh control and 140.85 s for the forward-and-backward pointer implementation. The five timed updates took 81.30 and 74.36 s respectively. Model setup was 7.32 and 7.31 s, and peak process RSS was 2.41 and 2.40 GiB. Storage-read counters are included per invocation. OS cache and startup variation make wall-time figures noisier than the synchronized update measurements. [Invocation and setup timings](kernel-audit/adapter-kernels/training.json)

### Expert adapters

The reference pads each active expert segment to a multiple of 128 rows for batched cuBLAS products. On a recorded 16,384-assignment route, this produces 202 tiles, or 25,856 submitted rows. Padding, matrix multiplication, fetching weights and reducing per-tile gradients all appear in the isolated timings. The segmented sum reads contiguous, expert-owned FP32 partials in tile order and stores the final BF16 gradient directly. [Stage timings and fixture](kernel-audit/adapter-kernels/phases.json)

The rank-16 expansion can read a tile's expert once, write only the active output rows and include the same BF16 scale/add rounding points as the reference. A Tensor Core variant passed the small unit fixture but changed training on update 3. On two real batches with trained adapters, changing the order of the 16 additions changed BF16 results near rounding boundaries. An explicitly ordered sequence of FP32 fused multiply-adds reproduced every cuBLAS output in all eight full-tensor comparisons at four tested tile sizes. This is an observation about the pinned library and shapes. [Expansion results](kernel-audit/adapter-kernels/serial.json) · [cuBLAS reproducibility](https://docs.nvidia.com/cuda/cublas/index.html#results-reproducibility)

The fully device-scheduled alternative also eliminates padded operands from the wide contractions and computes expert weight gradients using GPU segment offsets. Forward plus backward for physical expert layer 11 fell from 84.21 to 64.15 ms on one route and from 77.72 to 58.49 ms on another. Outputs and all six tested gradients changed on both. After five steps, development loss increased by 0.00471 nats/token, with a paired 95% interval of +0.00027 to +0.00926. This backend remains experimental. Punica's segmented LoRA inference kernels and SonicMoE's tile-aware forward/backward kernels provide precedents for removing padding. Their training arithmetic, workloads and hardware differ from this replay. [Device comparison](kernel-audit/adapter-kernels/device-probe.json) · [Punica](https://github.com/punica-ai/punica) · [SonicMoE](https://arxiv.org/abs/2512.14080)

The cuBLAS pointer-array variant sends each tile's input-row and expert-weight addresses from device memory. For the final partial tile it supplies enough trailing storage for a legal full-tile read, then masks inactive rows in the rank-16 result. At widths 1,152 and 2,304, both matrix orientations matched all reference values on the recorded real routing histogram with seeded BF16 operands. Nine alternating synchronized measurements included building pointer arrays, gathering or padding inputs, GEMM and cleaning the narrow output. Median time fell from 1.67–4.78 ms to 0.85–2.06 ms across the four cases. The backward variant builds zero-padded boundaries for partial tiles before contracting expert weight gradients, preventing another expert's rows from contributing. [cuBLAS pointer experiment](kernel-audit/adapter-kernels/pointer.json) · [cuBLAS batched GEMM interface](https://docs.nvidia.com/cuda/cublas/index.html#cublasgemmbatchedex)

### Attention, recomputation and launch overhead

The sink-attention implementation packs the learned position bias, scale, mask and sink column directly before the pinned FP32 softmax. Backward writes the original gradient components after the ATen softmax derivative. It retains the original query/key and probability/value products. All 1,800,522 sampled logits matched on a trained round-one adapter. Selective checkpointing then saved recomputation by retaining the early residual mixtures until backward. The four-state threshold increased peak GPU allocation by about 5.7 GiB. WSL restarted during a five-state trial before a valid measurement was written. The cause was undetermined. [Trained-logit comparison](kernel-audit/adapter-kernels/sink-parity.json) · [Update timings and peak allocation](kernel-audit/adapter-kernels/training.json)

One eager update warmed the allocator and optimizer, followed by capture and four graph replays on successive real batches. The graph included forward, backward and AdamW. Final state, RNG and all losses matched the eager reference. Capture took 2.49 s. Steady replay took 15.32–15.40 s versus about 15.64 s for the corresponding static-tile eager policy. Whole-update graph replay saves little on this configuration. Dynamic trimming and the other kernel changes yielded a larger gain. [Full graph results](kernel-audit/adapter-kernels/update-graph.json) · [Static-tile eager measurements](kernel-audit/routing/training.json) · [NVIDIA CUDA Graph constraints](https://docs.nvidia.com/dl-cuda-graph/latest/cuda-graph-basics/constraints.html)

### What still costs time

The instrumented serial replay submitted 587 dense CUTLASS, 192 grouped CUTLASS and 8 wide grouped NVFP4 calls in one update. Their wrapper intervals summed to 1.10 s. The true full-update timing includes BF16 adapters, packing, score computation, backward, optimizer work and synchronization. Hardware instruction occupancy and DRAM throughput were unavailable through CUPTI here. The source audit and synchronized end-to-end ablations establish which changes improve this workload. They do not establish a hardware-wide optimum. The grouped base uses the same SM12x scheduling family demonstrated in CUTLASS example 79d. [Native summary](kernel-audit/adapter-kernels/serial-native.json) · [Full projection trace](kernel-audit/adapter-kernels/serial-trace.json) · [NVIDIA 79d device-scheduled grouped FP4](https://github.com/NVIDIA/cutlass/blob/main/examples/79_blackwell_geforce_gemm/79d_blackwell_geforce_nvfp4_grouped_gemm.cu)

On a warmed serial-adapter update with sink fusion and depth-four checkpointing, the selected backward ATen multiplications produced 66.95 GiB of logical outputs in 1.336 s of stream intervals. Additions produced 42.30 GiB in 1.107 s, casts 24.94 GiB in 0.727 s and default batched matrix products 20.06 GiB in 1.319 s. These counts sum tensor extents at the operator boundary. Hardware DRAM traffic and custom-kernel execution require separate instrumentation. The shape breakdown includes 1,568 backward multiplications shaped 4 × 512 × 2,304. [Per-operator and shape records](kernel-audit/adapter-kernels/operators.json)

Compiling the complete physical layer 11 residual mixer reduced its median isolated forward/backward time from 24.41 to 15.57 ms, with changed output and state gradients. Compiling only its attention core gave 24.71 ms. Replacing expanded queries with a shared linear projection gave 23.19 ms and also changed results. Exact whole-update improvement requires preserving the reduction and shared-gradient accumulation order. A second opportunity is to isolate the wide contractions and weight-gradient accumulation in the device expert backend and recover the control arithmetic one operation at a time. [Residual timings and numerical differences](kernel-audit/adapter-kernels/residual-compile.json) · [PyTorch compile](https://docs.pytorch.org/docs/2.11/generated/torch.compile.html)

The standalone round-three checkpoint reproduced all 1,800,522 sampled logits with sink packing enabled. With one 512-token prompt and 32 generated tokens, the median of three alternating trials per path gave 488.8 versus 490.7 prefill tokens/s, 3.252 versus 3.265 decode tokens/s, and 10.58 versus 10.54 s end to end. The differences are small. Decode queries have one row and use the existing path. The original benchmark contains the longer 128-token, two-batch, two-context inference comparison. [Paired sink requests](kernel-audit/adapter-kernels/decode.json) · [Full inference grid](RESULTS.md)

The optional split-edge RMS kernel fused scale application, its ordered dot-product derivative and the pointwise variance correction while keeping the two input-gradient paths separate. All five updates, the final hashes, development outputs and 1,800,522 trained-checkpoint logits matched. Selected ATen backward multiplication outputs fell from 66.95 to 29.01 GiB and their stream intervals from 1.336 to 0.669 s. The custom kernel does part of that work, and full-model throughput remained 144.13 tokens/s. The measured end-to-end result favors leaving the serial recipe on the original ordered-edge RMS implementation. [Updated operator profile](kernel-audit/adapter-kernels/apply-operators.json) · [Fixed-weight RMS logits](kernel-audit/adapter-kernels/apply-parity.json)

The pointer-array training backend also reproduced every one of the 1,800,522 sampled round-one logits on identical trained adapters. [Trained pointer-array logits](kernel-audit/adapter-kernels/pointer-parity.json)

Fresh-process resume with both the serial and pointer-array recipes reproduced the next optimizer state, all 288 adapter tensors and RNG state on the reduced-width three-pass fixture. The CUDA suite, native projection comparisons, explicit loop gradient, sliding-window cache and Granite routing checks also passed. [Pointer-array resume](kernel-audit/adapter-kernels/pointer-resume.json) · [Serial resume](kernel-audit/adapter-kernels/resume.json) · [Regression results](kernel-audit/adapter-kernels/verification.json)

## Reproduction

Set `OFFICIAL` to the pinned release directory, `BASE` to the initial packed masters, `ADAPTERS` to the matching round-one resume file, `FINAL` to the round-three standalone packed directory, `DATA` to the prepared corpus and `OUT` to a fresh output directory. [Pinned environment](environment.json) · [Model and data revisions](source-pins.json) · [Preparation](../../INKLING.md)

```bash
set -eu
bash build.sh
bash build_cutlass.sh
export NVFP4_BACKEND=hybrid CUBLAS_WORKSPACE_CONFIG=:4096:8 INKLING_CUDA_BUDGET_GIB=84
export INKLING_GROUPED_EXPERTS=1 INKLING_FUSED_SWIGLU=lookup-scalar INKLING_FUSED_COMBINE=ordered
export INKLING_RELATIVE_BIAS=1 INKLING_SHORT_CONV_DX=1 INKLING_FUSED_ROW_SCALE=1
export INKLING_COMPACT_EXPERT_ACTIVATION=1 INKLING_NATIVE_TRANSPOSE=1 INKLING_FUSED_RMS=ordered-edges
bench() {
  INKLING_TILED_ADAPTER="$2" INKLING_FUSED_SINK="$3" python inkling_train.py bench \
    --model "$BASE" --data "$DATA" --out "$OUT/$1" --steps 5 --verify-bench-state --bench-dev \
    --microbatch 4 --loss-chunk-rows 256 --checkpointing --checkpoint-regions "$4"
}
bench lora-control epilogue-trim 0 residuals
bench direct-rows direct 0 residuals
bench tilesum-rows tile-sum 0 residuals
bench sink-tilesum tile-sum 1 residuals
bench sink-depth4 tile-sum 1 residuals-4
bench serial-depth4 serial 1 residuals-4
bench device-depth4 device 1 residuals-4
bench serial-confirm serial 1 residuals-4
bench pointer-depth4 pointer 1 residuals-4
bench pointer-grad-depth4 pointer-grad 1 residuals-4
bench pointer-confirm pointer-grad 1 residuals-4
INKLING_FUSED_RMS=ordered-apply bench ordered-apply serial 1 residuals-4
bench static-eager epilogue 0 residuals
INKLING_TILED_ADAPTER=epilogue python inkling_update_graph.py --model "$BASE" --data "$DATA" \
    --out "$OUT/graph.json" --reference "$OUT/static-eager"
export INKLING_TILED_ADAPTER=serial INKLING_FUSED_SINK=1
python inkling_adapter_phases.py --out "$OUT/phases.json"
python inkling_batched_pointer_probe.py --out "$OUT/pointer.json"
for probe in expand device residual; do
  extra=()
  if [[ "$probe" == residual ]]; then extra+=(--compile); fi
  python "inkling_${probe}_probe.py" --model "$BASE" --data "$DATA" --adapters "$ADAPTERS" \
    --out "$OUT/$probe.json" "${extra[@]}"
done
python inkling_operator_probe.py --model "$BASE" --data "$DATA" --out "$OUT/operators.json"
python inkling_decode_compare.py --feature sink --model "$FINAL" --data "$DATA" \
    --new-tokens 32 --prompt-tokens 512 --repeats 3 --out "$OUT/decode.json"
python -m unittest test_inkling_route test_inkling_sink test_inkling_elementwise \
    test_inkling_grouped test_inkling_backward test_inkling_benchmark
export INKLING_TILED_ADAPTER=pointer-grad
python inkling_decode_compare.py --feature pointer-grad --model "$BASE" --adapters "$ADAPTERS" \
    --data "$DATA" --parity-only --out "$OUT/pointer-parity.json"
python test_inkling_resume.py --model "$OFFICIAL" --checkpoint-regions residuals-4 \
    --loss-chunk-rows 256 --out "$OUT/resume.json"
```

# Inkling residual mixing, attention gradients and checkpoint loading on RTX Spark N1X

## Full-model training

The selected configuration delivered **173.39 and 173.71 predicted tokens/s** in fresh processes. The control delivered 149.11. Both selected runs reproduced every checked training and development result, with a peak of 73.26 GiB versus 78.53 GiB. The repeat is 2.76× the original 63.03 tokens/s. The 315.15 target requires another 1.81×, or 5.29 s less per update. Wall time for the whole five-update invocation, including setup, state hashing and development evaluation, was 140.24 s for the control and 131.53 s for the repeat.

| Full-model replay | Predicted tokens/s | Peak allocated GiB | Dev nats/token | Exact replay |
| --- | ---: | ---: | ---: | --- |
| Previous pointer-array backend, fresh control | 149.11 | 78.53 | 1.92267 | Yes |
| Joined RMS, four-state checkpoint policy | 156.24 | 76.50 | 1.92267 | Yes |
| Rematerialized normalized states | 156.49 | 73.27 | 1.92267 | Yes |
| Fused value and key gradients | 161.70 | 73.27 | 1.92267 | Yes |
| 128-thread RMS at hidden width 2,304 | 162.48 | 73.27 | 1.92267 | Yes |
| Shared message normalization per loop pass | 162.24 | 72.95 | 1.92267 | Yes |
| Shared messages plus transient decoded controls | 162.00 | 72.81 | 1.92267 | Yes |
| Fused gradients with TF32 allowed | 163.17 | 73.27 | 1.92413 | No |
| Query-major relative-bias gradient | 163.38 | 73.27 | 1.92267 | Yes |
| Query-major gradient and cropped distance bank | 164.93 | 73.26 | 1.92267 | Yes |
| Ordered one-warp sink backward | 165.63 | 73.27 | 1.92267 | Yes |
| Fused pointwise message gate | 161.33 | 73.48 | 1.92267 | Yes |
| Direct gradient into residual input buffers | 164.51 | 73.27 | 1.92267 | Yes |
| Memory-efficient SDPA for sliding attention | 164.28 | 70.01 | 1.92744 | No |
| Combined candidates | 173.39 | 73.26 | 1.92267 | Yes |
| Selected configuration, fresh repeat | 173.71 | 73.26 | 1.92267 | Yes |

Allowing TF32 yielded 163.17 tokens/s, with a development loss change of +0.00146 nats/token (paired document-bootstrap 95% interval -0.00247 to +0.00524). The sampled development logit relative L2 difference was 0.1132. The candidate changed the training trajectory.

The efficient sliding-attention backend yielded 164.28 tokens/s, with a development loss change of +0.00477 nats/token (paired document-bootstrap 95% interval -0.00068 to +0.01010). The sampled development logit relative L2 difference was 0.1008. The candidate changed the training trajectory. The efficient backend applies only to supported training shapes. Its development pass uses ordinary packed sink attention.

The November 30, 2026 runs use the released three-pass architecture, the same packed NVFP4 masters, rank-16 BF16 LoRA, training data, seed, microbatch of four and 512 predicted positions per sequence. Throughput divides 6,144 positions by the synchronized time for updates 3–5. Update 1 warms up and update 2 records native calls. The control checkpoints residual stacks from depth four. The rematerializing kernels use no whole-residual checkpoints and retain the same 256-row chunked head/loss. Development covers 30 articles, 15,360 targets and eight forced-choice prompts. Exact replay checks each update loss, adapter and optimizer digest, CUDA RNG digest, per-document loss, prompt records and sampled development logits. These five-update runs test implementation changes. The original 384-update experiment measured final model quality. [Settings and individual updates](kernel-audit/residual-mixer/training.json) · [Three-round test quality](RESULTS.md)

## Kernel audit

| Path | Implementation and local evidence | Remaining work |
| --- | --- | --- |
| Base projection forward and input gradients | Native block-scaled E2M1×E2M1 MMA on SM121a. A traced full update uses dense CUTLASS, device-grouped CUTLASS and a separate wide-grouped path. | Tune the frequent routed shapes using actual row histograms. Hardware occupancy and DRAM transaction counters were unavailable in this WSL environment. |
| Residual and message attention | The new CUDA kernel normalizes completed and partial states from their existing buffers. Backward retains the inputs, inverse RMS and small softmax probabilities. It reconstructs normalized values for the probability gradient. Its fused variant computes value and key gradients and applies the RMS derivative directly into the two destination buffers. | The query-score and probability-gradient products still reconstruct or consume full-width normalized rows. Check the reduction order at the actual head width before replacing those contractions. |
| Token attention | A query-major relative-bias gradient avoids a layout copy. The trimmed variant skips unreachable distance-bank columns and checks the distance matrix version. An ordered sink backward combines probability-gradient padding, the FP32 warp reduction and BF16 gradient extraction. | Measure attention backward inclusive of repeated KV heads, learned sinks and the gradient of the input-conditioned relative bias. Forward alone understates this cost. |
| Experts and BF16 adapters | Active-row grouped FP4, ordered top-eight combine and tiled pointer-array LoRA run on the real routing distribution. On the profiled update, the 192 grouped base intervals, including pack and scale, total 1.14 s. | The trimmed adapter path still reads a tile count on the host. Test device scheduling against reference weight gradients and final training quality. The previous device-only trial changed the optimizer state. |
| Gates, activations and convolution | Frozen controls retain packed masters. A pointwise candidate joins the two gate branches' final multiply/add and derivatives. The four-tap frozen convolution uses a custom input gradient. | Inspect the gate projections and saved tensors. The measured gate forward totals 0.62 s, while the pointwise fusion alone makes little difference. |
| Loss and optimizer | The profiled update spends 0.234 s on head/loss forward and 0.055 s on AdamW. | Preserve chunking for memory headroom. Even eliminating AdamW entirely would save less than 0.5% on this trace. |
| Checkpoint storage | Each physical tensor has one packed owner. The loader constructs on the meta device and assigns state one shard at a time. The optional mapped loader maps each shard before copying its tensor storage onto CUDA. | Choose loader settings with cold-hinted and warm timings from the deployment filesystem. Measure checkpoint and validation wall time separately from predicted tokens/s. |

The full-model component profile for the fused-gradient mixer measured 4.52 s on backbone forward, 0.23 s on head/loss, 7.96 s on backward and 0.055 s on AdamW. Expert forward took 1.34 s inclusive, sliding attention 1.16 s and full attention 0.29 s. Nested module and projection intervals overlap. The fivefold target allows 6.50 s per update, so backward alone already exceeded that budget on this profile. Reaching it requires improvements across backward and forward. [Component timings](kernel-audit/residual-mixer/update-components.json) · [Native projection summary](kernel-audit/residual-mixer/native.json) · [Projection trace](kernel-audit/residual-mixer/trace.json) · [Expert scheduling and numerical tradeoffs](ADAPTER-KERNELS.md)

The assembled direct gradient kernel uses 56 registers per thread and 128 bytes of shared memory per block for one through four queries. The assembler reports zero spill loads and stores for these specializations. Dynamic occupancy still depends on dispatch and the rest of the workload. [SM121a assembler report](kernel-audit/residual-mixer/residual-ptxas.txt)

The selected configuration's instrumented backward took 7.24 s. Autograd node pre/post hooks add overhead. The largest measured node families, attributed to the innermost recorded forward module, were InklingExperts (2.17 s), Inkling2LoopSlidingAttention (1.26 s), Inkling2LoopMessageGate (0.83 s), outside measured modules (0.76 s). [Backward node and module intervals](kernel-audit/residual-mixer/backward-nodes.json) The largest individual node types were `TiledProjectionBackward` (1.01 s across 96 calls), `MulBackward0` (0.82 s across 1544 calls), `GroupedBaseBackward` (0.61 s across 96 calls), `BmmBackward0` (0.54 s across 672 calls).

The next experiments to prioritize are the two largest attributed backward families. For experts, isolate pointer-array construction, boundary padding and per-tile weight-gradient reduction at the recorded route sizes. For sliding attention, time KV repetition, bias gradients and softmax together on the 24-query-head, eight-KV-head geometry. The repeated end-to-end result still needs roughly 5.3 seconds less per update. [Expert timing breakdown](kernel-audit/adapter-kernels/phases.json) · [Attention-core comparison](kernel-audit/routing/attention.json)

## Related implementations

Moonshot's Block Attention Residuals aggregates across depth and describes reusing computations on completed blocks. In Inkling the twelve message consumers in a loop pass read the same prior states. The reuse experiment shares normalized values while preserving a separate gradient edge for each consumer, invalidates on version or identity changes, and releases the entry at the pass boundary. Score and output arithmetic follows the pinned Inkling implementation. [Moonshot implementation](https://github.com/MoonshotAI/Attention-Residuals) · [Attention Residuals paper](https://arxiv.org/abs/2603.15031)

The sink backward follows ATen's persistent-softmax reduction order and preserves the intermediate BF16 rounding points. PyTorch's FlashAttention-4 integration documents a limitation on backward through captured bias tensors in score modifications and directs that case to Triton. cuDNN documents a broadcast per-head sink. Inkling supplies a per-query sink and an input-conditioned bias, both with gradients. The memory-efficient SDPA experiment appends a zero key/value for the sink. It tests the operator on this GPU and these shapes. [Pinned ATen persistent softmax](https://github.com/pytorch/pytorch/blob/70d99e998b4955e0049d13a98d77ae1b14db1f45/aten/src/ATen/native/cuda/PersistentSoftmax.cuh) · [PyTorch FlexAttention and FA4 limitations](https://pytorch.org/blog/flexattention-flashattention-4-fast-and-flexible/) · [cuDNN sink shape and derivative](https://docs.nvidia.com/cudnn/latest/operations/Attention/) · [Real sliding-attention core probe](ROUTING.md)

NVIDIA's 1 PFLOP DGX Spark specification includes hardware sparsity. The local N1X executes dense FP4 within each selected expert. Packed master coverage, native projection instruction coverage and whole-update throughput answer different questions. The published checkpoint contains all 26,070,385,152 learned text values in 693 packed masters. Adapter optimization uses BF16 and the trainer uses higher precision for softmax, reductions and optimizer state. [Machine specification](https://www.nvidia.com/en-us/products/workstations/dgx-spark/) · [Native instructions](native-instructions.txt) · [Master inventory and checkpoint](RESULTS.md)

## Inference, reload and regression

The trained round-one adapter and the standalone round-three checkpoint each reproduced all 1,800,522 sampled logits for one prompt and eight cached continuation steps. On the standalone checkpoint, three alternating 512-prompt/32-output trials per configuration gave median prefill 499.5 → 512.8 tokens/s, decode 3.151 → 3.227 tokens/s, and request time 10.86 → 10.61 s. Single-token decode generally takes the short-query path. A separate reduced-width fresh-process test reproduced the next optimizer update, RNG and all 288 adapter tensors. [Round-one parity](kernel-audit/residual-mixer/parity.json) · [Standalone inference trials](kernel-audit/residual-mixer/decode.json) · [Resume](kernel-audit/residual-mixer/resume.json) · [GPU regression tests](kernel-audit/residual-mixer/regression.txt) · [Three-pass, sliding-window, native projection and Granite checks](kernel-audit/residual-mixer/compatibility.json)

The physical layer 11 probe used trained inputs with shape 4 × 512 × 2 completed states × 2,304, plus the partial state and three queries. Median forward plus input-gradient time was 25.76 ms for the original and 12.43 ms for the direct gradient kernel. Outputs and both gradients were bitwise equal. [Layer-level distributions](kernel-audit/residual-mixer/layer.json)

The packed loader used the same round-three checkpoint on WSL ext4 for two ordinary and two mapped cold/warm pairs, in ABBA order. Each worker initialized CUDA first and synchronized it after assigning the final weight. Cold workers issued a file-cache eviction hint on each shard. Linux could reclaim cache under the 3 GiB host memory-high setting. Every loader produced the same full sentinel-logit digest. RSS includes the sentinel forward. [Per-worker timings and I/O](kernel-audit/residual-mixer/load.json) · [PyTorch mapped checkpoint loading](https://docs.pytorch.org/tutorials/recipes/recipes/module_load_state_dict_tips.html)

| Loader | Cold-hinted seconds | Warm seconds | Maximum process RSS, GiB |
| --- | --- | --- | ---: |
| Ordinary | 6.94, 6.83 | 6.83, 6.84 | 1.91 |
| Mapped | 5.90, 6.33 | 5.57, 5.79 | 1.56 |

The cold-hinted median changed from 6.88 to 6.12 s (11.1% less elapsed time). The warm median changed from 6.84 to 5.68 s (16.9% less elapsed time). For repeated local restarts, the measured setting is `INKLING_MMAP_LOAD=1`. It affects checkpoint loading only.

## Reproduction

Use the pinned environment, model and data preparation in the Inkling instructions. Set `BASE` to the initial packed checkpoint, `FINAL` to round three, `ADAPTERS` to the matching round-one resume snapshot, `OFFICIAL` to the local release, `DATA` to the prepared corpus and `OUT` to a fresh directory. [Environment](environment.json) · [Preparation instructions](../../INKLING.md)

```bash
set -eu
bash build.sh
bash build_cutlass.sh
export NVFP4_BACKEND=hybrid CUBLAS_WORKSPACE_CONFIG=:4096:8 INKLING_CUDA_BUDGET_GIB=84
export INKLING_GROUPED_EXPERTS=1 INKLING_TILED_ADAPTER=pointer-grad INKLING_FUSED_SWIGLU=lookup-scalar
export INKLING_FUSED_COMBINE=ordered INKLING_SHORT_CONV_DX=1 INKLING_FUSED_ROW_SCALE=1
export INKLING_COMPACT_EXPERT_ACTIVATION=1 INKLING_NATIVE_TRANSPOSE=1 INKLING_FUSED_RMS=ordered-edges
bench() {
  name=$1
  shift
  python inkling_train.py bench --model "$BASE" --data "$DATA" --out "$OUT/$name" --steps 5 \
    --verify-bench-state --bench-dev --microbatch 4 --loss-chunk-rows 256 "$@"
}
export INKLING_FUSED_SINK=1 INKLING_RELATIVE_BIAS=1 INKLING_JOINED_RESIDUAL=0 INKLING_MESSAGE_MIX=0
bench control --checkpointing --checkpoint-regions residuals-4
export INKLING_JOINED_RESIDUAL=direct
export INKLING_RELATIVE_BIAS=trim
export INKLING_FUSED_SINK=ordered
export INKLING_MESSAGE_MIX=0
bench candidate
bench repeat
python inkling_timings.py training "$OUT/control" "$OUT/repeat" --compare-checkpointing --out "$OUT/timings.json"
python inkling_decode_compare.py --model "$BASE" --adapters "$ADAPTERS" --data "$DATA" \
  --feature residual-recipe --parity-only --out "$OUT/parity.json"
python inkling_decode_compare.py --model "$FINAL" --data "$DATA" --feature residual-recipe \
  --batch 1 --prompt-tokens 512 --new-tokens 32 --repeats 3 --out "$OUT/decode.json"
python test_inkling_resume.py --model "$OFFICIAL" --out "$OUT/resume.json" --loss-chunk-rows 256
for mode in 0 1; do
  INKLING_MMAP_LOAD=$mode python inkling_infra.py --packed --model "$FINAL" --out "$OUT/io-$mode"
done
```

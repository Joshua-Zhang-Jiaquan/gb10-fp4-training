# Inkling 2 Mini on GB10 and N1X

The three-round measurements include the official release, initial packed checkpoint, live adapters and independently reloaded checkpoints. [Held-out quality, training throughput, inference and load times](results/inkling/RESULTS.md)

For inference on the merged checkpoint, build the grouped extension with `build_cutlass.sh` and enable `INKLING_GROUPED_EXPERTS=1`. In four tested shapes it reduced median time to first token by 2.23–3.11× with identical sampled logits. For continued training, the grouped base with standard PyTorch adapters reproduced all five replay losses and all development document scores. Its optimizer state differed from padded training. The faster adapter and activation experiments have separate precision and gradient measurements. [Grouped training and inference audit](results/inkling/ACTIVE-ROWS.md)

This experiment uses the text backbone of `thinkingmachines/Inkling-2-Mini` with its fixed three-pass loop. Layers 6 through 17 reuse one set of weights and adapters. The tokenizer, weights and auxiliary checkpoint come from revision `c9d028302cd0f035fdf8e7e91f089a4ce94d2195`. The tensor inventory covers 26,070,385,152 physical text values, including the padded output vocabulary. It accounts separately for vision, the auxiliary predictor and quantization scales.

The reference loads the published NVFP4/MXFP8 weights through Transformers 5.24.1. Its eager expert implementation expands those weights for BF16 computation. The native path preserves the published NVFP4 expert codes and scales, permutes fused gate/up rows for the Transformers convention, and uses per-token NVFP4 activation scales. Each group of 16 activation values uses the lower-error of two candidate scales under mean absolute error. Input-gradient GEMMs use a requantized transpose of the packed master. The BF16 training control decodes the same canonical weights once, reuses a transposed view for backward and uses the same activation quantizer. Reports identify the backend and memory placement for each measurement.

The reference supplies the original FP32 expert scales to the upstream decoder. Transformers 5.24.1 normally casts every input of that converter to the destination parameter type. A comparison on layer 0, expert 0's down projection found that this cast changed 1,066,476 decoded BF16 values out of 2,654,208. Preserving the published scales reproduced all 2,654,208 values. The stage that imports layers 0–19 compares their decoded weights against this reference before freeing each original layer. See the [experiment log](results/inkling/EXPERIMENT.md).

## Reproduce the experiment

Use an ARM64 CUDA environment on the target machine. The original Granite environment used PyTorch 2.11.0+cu128. For Inkling, install Transformers 5.24.1 in an isolated environment or import path. On this system the MXFP8 reference decoder also needs NVRTC 12.9.86 to compile `torch.exp2` for compute capability 12.1. Point `LD_PRELOAD` at that runtime's `libnvrtc.so.12` and add its directory to `LD_LIBRARY_PATH` when using the cu128 wheel. Build the native kernels as described in the repository README.

Set `MODEL` to the pinned local release, `WIKITEXT` to the pinned WikiText-103 raw parquet directory, and `DATA` and `RUN` to local output directories. Keep sufficient space for the initial packed checkpoint, per-round checkpoints and resumable adapter/optimizer state.

Training uses the WikiText-103 training split. The development and final test sets come from separate articles in its validation split. Sorting eligible article hashes and alternating assignments gives 30 documents in each set. Each supplies 512 next-token targets. Training excludes duplicate articles and never predicts across document boundaries. [Split and token-array hashes](results/inkling/data-manifest.json)

```bash
export NVFP4_BACKEND=hybrid HF_HUB_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export INKLING_CUDA_BUDGET_GIB=84 INKLING_COMPACT_EXPERT_ACTIVATION=0 INKLING_FUSED_ROW_SCALE=0
python inkling_inventory.py --model "$MODEL" --output source-inventory.json
python inkling_data.py --model "$MODEL" --data "$WIKITEXT" --out "$DATA"
python test_inkling.py --model "$MODEL"
python test_inkling_resume.py --model "$MODEL" --out reduced-resume.json
python inkling_verify_import.py --shard "$MODEL/model-00001-of-00001.safetensors" --out import.json
python inkling_verify_import.py --scale-precision --shard "$MODEL/model-00001-of-00001.safetensors" --out scale-inputs.json
python inkling_expert_bench.py --model "$MODEL" --shard "$MODEL/model-00001-of-00001.safetensors" --out expert-bench.json
INKLING_FUSED_UNPACK=0 python inkling_train.py prepare --model "$MODEL" --data "$DATA" --out "$RUN/prepare"
python inkling_verify_import.py --shard "$MODEL/model-00001-of-00001.safetensors" --full-logits "$RUN/prepare/official/dev-logits.npy" --data "$DATA" --out full-import.json
```

Preparation evaluates the official release, benchmarks inference and measures the effects of enabling the native released experts, converting the final four expert layers, converting attention and the head, and packing the remaining text weights. `packed-initial` contains the standalone tokenizer, model configuration, per-layer packed state and manifest. Load it with `inkling_model.load_packed`.

```bash
BASE="$RUN/prepare/packed-initial"
export INKLING_FUSED_UNPACK=1
python inkling_train.py train --model "$BASE" --data "$DATA" --out "$RUN/round-1" --round 1 --steps 128 --microbatch 4 --checkpointing
python inkling_train.py verify --model "$BASE" --data "$DATA" --out "$RUN/round-1" --round 1 --steps 128 --microbatch 4 --checkpointing
python inkling_eval.py --packed --model "$RUN/round-1/packed" --data "$DATA" --out "$RUN/reload-1" --verify-against "$RUN/round-1/merged"
python inkling_train.py bench --compute cached-bf16 --model "$BASE" --data "$DATA" --out "$RUN/bench-bf16" --steps 8 --microbatch 2 --checkpointing
python inkling_train.py bench --compute native --model "$BASE" --data "$DATA" --out "$RUN/bench-fp4" --steps 8 --microbatch 2 --checkpointing
python inkling_eval.py --packed --bench --model "$BASE" --data "$DATA" --out "$RUN/initial-inference"
python inkling_eval.py --packed --bench --model "$RUN/round-1/packed" --data "$DATA" --out "$RUN/merged-inference"
python inkling_profile.py train --model "$BASE" --data "$DATA" --out "$RUN/profile"
python inkling_profile.py inference --model "$BASE" --data "$DATA" --out "$RUN/profile"
python inkling_unpack_bench.py --model "$BASE" --data "$DATA" --expected-logits "$RUN/prepare/all_text/dev-logits.npy" --out "$RUN/unpack-comparison.json"
python inkling_route_bench.py --model "$BASE" --data "$DATA" --out "$RUN/expert-activation.json"
python inkling_decode_compare.py --model "$BASE" --data "$DATA" --out "$RUN/decode-optimization.json"
python inkling_infra.py --packed --model "$BASE" --out "$RUN/load-times"
python inkling_timings.py training "$RUN/bench-bf16" "$RUN/bench-fp4" --out "$RUN/training-comparison.json"
python inkling_timings.py inference "$RUN/prepare/official" "$RUN/merged-inference" --out "$RUN/inference-comparison.json"
```

Each training round starts with fresh rank-16, alpha-32 adapters on attention and routed expert matrices. One update uses 2,048 predicted positions. `--stop-after` saves a resumable state and `--resume` continues the same round. After a round, compare the document-paired development losses for the initial packed base, live adapter and merged model. A subsequent round uses the preceding packed directory and the next `--round` number. For final evaluation, select `--split test`. Supply the round's `resume.pt` with `--adapters` and its pre-round base to evaluate the live adapter. The text prompts form a small forced-choice regression suite.

Round one retained its learning gain on development data. To repeat the extension and checkpoint selection, run the following in Bash after the round-one reload. The score file for each merged state comes from a fresh process.

```bash
for i in 2 3; do
  prev="$RUN/round-$((i-1))/packed"
  python inkling_train.py train --model "$prev" --data "$DATA" --out "$RUN/round-$i" --round "$i" --steps 128 --microbatch 4 --checkpointing || exit 1
  python inkling_eval.py --packed --model "$RUN/round-$i/packed" --data "$DATA" --out "$RUN/reload-$i" --verify-against "$RUN/round-$i/merged" || exit 1
done
BEST=$(python - "$RUN" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
scores = {i: json.loads((root / f"reload-{i}/dev.json").read_text())["nats_per_target"] for i in (1, 2, 3)}
best = min(scores, key=scores.get)
lock = root / "selected-round.json"
record = json.dumps({"round": best, "development_nll": scores}, indent=2) + "\n"
if lock.exists() and lock.read_text() != record:
    raise RuntimeError("development selection changed")
lock.write_text(record)
print(best)
PY
) || exit 1
python inkling_eval.py --model "$MODEL" --data "$DATA" --split test --out "$RUN/test-official" || exit 1
python inkling_eval.py --packed --model "$BASE" --data "$DATA" --split test --out "$RUN/test-initial" || exit 1
prev="$BASE"
round_args=()
for i in 1 2 3; do
  python inkling_eval.py --packed --model "$prev" --adapters "$RUN/round-$i/resume.pt" --data "$DATA" --split test --out "$RUN/test-live-$i" || exit 1
  prev="$RUN/round-$i/packed"
  python inkling_eval.py --packed --model "$prev" --data "$DATA" --split test --out "$RUN/test-merged-$i" || exit 1
  round_args+=(--round "$RUN/test-live-$i" "$RUN/test-merged-$i")
done
python inkling_quality_compare.py --split test --official "$RUN/test-official" --initial "$RUN/test-initial" "${round_args[@]}" --out "$RUN/quality-test.json"
python inkling_eval.py --packed --bench --model "$RUN/round-$BEST/packed" --data "$DATA" --verify-against "$RUN/reload-$BEST" --out "$RUN/final-inference"
python inkling_infra.py --packed --model "$RUN/round-$BEST/packed" --out "$RUN/load-final"
python inkling_timings.py inference "$RUN/prepare/official" "$RUN/final-inference" --out "$RUN/inference-before-after.json"
python inkling_checkpoint_speed.py --initial "$BASE" --final "$RUN/round-$BEST/packed" --data "$DATA" --out "$RUN/alternating-checkpoints.json"
```

To compare scale policies with identical learned adapters, run `inkling_train.py remerge` with the original model, data, round number, microbatch and training options. Pass `--training-run` with the completed round directory, `--merge-scales preserve` and a fresh output directory. It checks the saved step and reproduces live logits and document losses before applying the alternate merge. The allocator budget for the N1X training trials is 84 GiB, set with `INKLING_CUDA_BUDGET_GIB=84`. This leaves space for the Windows display and driver allocations.

The outputs distinguish reduced-width regression tests, release-layer microbenchmarks with seeded inputs, and end-to-end measurements. Inference uses greedy decoding with DSpark disabled. The timed prompts use the first one or two 512-token development inputs. The 2,048-token condition repeats each input four times. Inputs are already tokenized and on the device when the timer starts. Prefill throughput divides the number of input tokens by time to the first selected token. Decode throughput covers the remaining 127 tokens of a fixed 128-token request. The infrastructure probe measures two fresh processes and requests eviction of the checkpoint's file pages before the first load.

The default control and embedding decoder expands the E2M1 payload, E4M3 block scale and FP32 outer scale in one CUDA kernel. It writes the original computation dtype. Set `INKLING_FUSED_UNPACK=0` for the PyTorch implementation used in the initial staged evaluations. The full-model unpack comparison times both implementations on one checkpoint with alternating trial order.

Fresh native training rounds compute SwiGLU only for routed assignments when padding more than doubles the row count. Resume, verify and remerge inherit the original training setting from the run log. Set `INKLING_COMPACT_EXPERT_ACTIVATION=0` to reproduce the published three-round quality experiment, or `1` to select compact activation explicitly in a benchmark. The route benchmark compares outputs, input gradients, routing-weight gradients and adapter gradients at three observed padding ratios. [Kernel audit, comparisons and next experiments](results/inkling/KERNEL-AUDIT.md)

Current builds fuse FP32 row scaling into one CUDA pass over the fresh BF16 GEMM result. This preserves the original BF16 rounding before multiplication. Older binaries automatically use the PyTorch expression. For optimized new training, unset the two reproduction overrides `INKLING_COMPACT_EXPERT_ACTIVATION` and `INKLING_FUSED_ROW_SCALE`.

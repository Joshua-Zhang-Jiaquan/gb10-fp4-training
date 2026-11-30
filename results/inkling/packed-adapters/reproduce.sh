#!/usr/bin/env bash
# Run from the repository root in the N1X training environment.
# BASE = prepared standalone NVFP4 checkpoint, DATA = pinned token arrays,
# RAW = pinned WikiText parquet directory, PRIOR = prior BF16-adapter resume file.
set -euo pipefail
: "${BASE:?}" "${DATA:?}" "${RAW:?}" "${PRIOR:?}" "${RUN:?choose a fresh local directory}"
PY=${PY:-python}
source results/inkling/kernel-audit/rank-expansion/selected.env
mkdir -p "$RUN/evidence"
out="$RUN/evidence"
core=(--model "$BASE" --data "$DATA" --microbatch 4 --loss-chunk-rows 256 --cuda-graph --skip-empty-fill)
trial() (
    label=$1
    shift
    nvidia-smi --query-gpu=timestamp,pstate,clocks.sm,utilization.gpu,power.draw,temperature.gpu --format=csv,nounits -l 2 > "$RUN/$label-device.csv" &
    monitor=$!
    trap 'kill "$monitor" 2>/dev/null || true' EXIT
    "$PY" inkling_train.py bench "${core[@]}" --out "$RUN/$label" --steps 16 --bench-dev --verify-bench-state "$@"
)
round_run() {
    label=$1
    shift
    /usr/bin/time -o "$out/$label-wall-seconds.txt" -f %e "$PY" inkling_train.py train "${core[@]}" --out "$RUN/$label" --round 1 --steps 128 --save-every 128 "$@"
}
"$PY" inkling_adapter_confirmation.py prepare --source "$RAW" --existing "$DATA" --model "$BASE" --out "$RUN/confirmation"
"$PY" inkling_adapter_products_probe.py --model "$BASE" --data "$DATA" --adapters "$PRIOR" --out "$out/products.json"
nv=(--adapter-storage nvfp4)
trial control-a
trial packed-b "${nv[@]}"
trial abba-a
trial abba-c1 "${nv[@]}" --adapter-kernel fused
trial abba-c2 "${nv[@]}" --adapter-kernel fused
trial abba-a2
trial packed-preserve "${nv[@]}" --adapter-scales preserve
trial packed-direct "${nv[@]}" --adapter-kernel direct
trial packed-hybrid "${nv[@]}" --adapter-kernel hybrid
"$PY" inkling_adapter_results.py freeze --root "$RUN" --out "$out/frozen.json"
read -r kernel scale < <("$PY" -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d["adapter_kernel"],d["adapter_scales"])' "$out/frozen.json")
candidate=("${nv[@]}" --adapter-kernel "$kernel" --adapter-scales "$scale")
trial final-a
trial final-b "${candidate[@]}"
trial final-b2 "${candidate[@]}"
trial final-a2
round_run round-bf16 --adapter-audit
round_run round-packed --adapter-audit "${candidate[@]}"
if [[ "$kernel" != decoded ]]; then
    round_run round-decoded --adapter-audit "${nv[@]}" --adapter-scales "$scale"
fi
for run in round-bf16 round-packed; do
    for stage in live merged; do
        weights=(--model "$RUN/$run/packed")
        if [[ "$stage" == live ]]; then weights=(--model "$BASE" --adapters "$RUN/$run/resume.pt"); fi
        "$PY" inkling_eval.py --packed "${weights[@]}" --data "$RUN/confirmation" --out "$RUN/$run/confirm-$stage" --split confirmation
    done
done
for stage in live merged; do
    "$PY" inkling_adapter_confirmation.py compare --reference "$RUN/round-bf16/confirm-$stage/confirmation.json" --candidate "$RUN/round-packed/confirm-$stage/confirmation.json" --out "$out/quality-$stage.json"
done
if [ -d "$RUN/round-decoded/packed" ]; then
 for stage in live merged; do
   weights=(--model "$RUN/round-decoded/packed")
   if [ "$stage" = live ]; then weights=(--model "$BASE" --adapters "$RUN/round-decoded/resume.pt"); fi
   "$PY" inkling_eval.py --packed "${weights[@]}" --data "$RUN/confirmation" --out "$RUN/round-decoded/confirm-$stage" --split confirmation
   "$PY" inkling_adapter_confirmation.py compare --reference "$RUN/round-bf16/confirm-$stage/confirmation.json" --candidate "$RUN/round-decoded/confirm-$stage/confirmation.json" --out "$out/storage-$stage.json"
   "$PY" inkling_adapter_confirmation.py compare --reference "$RUN/round-decoded/confirm-$stage/confirmation.json" --candidate "$RUN/round-packed/confirm-$stage/confirmation.json" --out "$out/arithmetic-$stage.json"
 done
fi
mkdir -p "$RUN/verify-packed"
ln -s "$(realpath "$RUN/round-packed/parity-step1.pt")" "$RUN/verify-packed/parity-step1.pt"
cp "$RUN/round-packed/parity-step2.json" "$RUN/verify-packed/"
"$PY" inkling_train.py verify "${core[@]}" --round 1 --steps 128 "${candidate[@]}" --out "$RUN/verify-packed"
"$PY" inkling_train.py remerge "${core[@]}" --round 1 --steps 128 "${candidate[@]}" --training-run "$RUN/round-packed" --out "$RUN/remerge-packed"
"$PY" inkling_eval.py --packed --model "$RUN/round-packed/packed" --data "$DATA" --out "$RUN/round-packed/reloaded" --verify-against "$RUN/round-packed/merged"
"$PY" inkling_adapter_results.py verify-remerge --root "$RUN" --out "$out/remerge.json"
round_run clean-bf16
round_run clean-packed "${candidate[@]}"
if [[ "${REPEAT_QUALIFICATION:-0}" == 1 ]]; then
    trial repeat-a
    trial repeat-b "${candidate[@]}"
    trial repeat-b2 "${candidate[@]}"
    trial repeat-a2
fi
"$PY" inkling_adapter_results.py audit --root "$RUN" --out "$out/persistence.json"
"$PY" inkling_adapter_results.py report --root "$RUN" --out "$out/training.json"

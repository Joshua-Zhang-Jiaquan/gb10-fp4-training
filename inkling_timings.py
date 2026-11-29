"""Compare two Inkling timing runs with matching workloads using only their JSON records."""

import argparse
import json
from pathlib import Path
from statistics import median

import numpy as np


def distribution(values):
    if not values or not all(np.isfinite(v) and v > 0 for v in values):
        raise ValueError("expected finite, positive measurements")
    return {
        "n": len(values),
        "median": median(values),
        "p95": float(np.quantile(values, 0.95)),
        "min": min(values),
        "max": max(values),
    }


def training(folder):
    rows = [json.loads(s) for s in (folder / "updates.jsonl").read_text().splitlines()]
    setup = next(row for row in rows if row["stage"] == "load")
    steps = [r for r in rows if r["stage"] == "update"]
    if [r["step"] for r in steps] != list(range(1, setup["round_steps"] + 1)):
        raise ValueError(f"incomplete or duplicated updates in {folder}")
    times = [r["seconds"] for r in steps if r["step"] > 2 and not r["traced"]]
    settings = {
        k: setup[k]
        for k in (
            "base_path",
            "round",
            "seed",
            "lr",
            "microbatch",
            "checkpointing",
            "train_sha256",
            "round_steps",
        )
    }
    return settings, {
        "compute": setup["compute"],
        "fused_value_unpack": setup.get("fused_value_unpack", False),
        "fused_row_scale": setup.get("fused_row_scale", False),
        "grouped_products": setup.get("grouped_products", False),
        "fused_combine": setup.get("fused_combine", False),
        "segmented_adapter": setup.get("segmented_adapter", False),
        "tiled_adapter": setup.get("tiled_adapter", False),
        "fused_swiglu": setup.get("fused_swiglu", False),
        "checkpoint_every": setup.get("checkpoint_every", 1),
        "checkpoint_regions": setup.get("checkpoint_regions", False),
        "loss_chunk_rows": setup.get("loss_chunk_rows", 0),
        "cache_controls": setup.get("cache_controls", False),
        "fast_relative_bias": setup.get("fast_relative_bias", False),
        "fused_rms": setup.get("fused_rms", False),
        "float32_matmul_precision": setup.get("float32_matmul_precision", "highest"),
        "message_mix": setup.get("message_mix", False),
        "joined_residual": setup.get("joined_residual", False),
        "fused_sink": setup.get("fused_sink", False),
        "native_transpose": setup.get("native_transpose", False),
        "short_conv_dx": setup.get("short_conv_dx", False),
        "compact_expert_activation": setup.get("compact_expert_activation", False),
        "predicted_positions_per_update": 2048,
        "measured_update_seconds": distribution(times),
        "predicted_tokens_per_second": 2048 * len(times) / sum(times),
        "peak_allocated_bytes": max(r["peak_cuda_allocated_bytes"] for r in steps),
        "all_update_seconds": sum(r["seconds"] for r in steps),
    }


def inference(folder):
    records = json.loads((folder / "inference.json").read_text())
    settings = json.loads((folder / "inference-settings.json").read_text())
    metrics = ("ttft_s", "prefill_tokens_s", "decode_tokens_s", "end_to_end_s")
    summary = {}
    for batch in (1, 2):
        for length in (512, 2048):
            rows = [
                r
                for r in records
                if (r["batch"], r["prompt_tokens"]) == (batch, length)
            ]
            ok = [r for r in rows if "error" not in r]
            key = f"batch{batch}_prompt{length}"
            if len(ok) != settings["repeats"]:
                summary[key] = {
                    "incomplete": True,
                    "completed": len(ok),
                    "errors": [r["error"] for r in rows if "error" in r],
                }
                continue
            if any(r["new_tokens_per_sequence"] != 128 for r in ok) or len(
                {r["repeat"] for r in ok}
            ) != len(ok):
                raise ValueError(
                    f"unexpected decode workload or duplicated trial in {folder} {key}"
                )
            summary[key] = {m: distribution([r[m] for r in ok]) for m in metrics}
            summary[key]["peak_allocated_bytes"] = max(
                r["peak_torch_allocated_bytes"] for r in ok
            )
    return {k: settings[k] for k in ("torch", "device", "repeats")}, summary


def compare(action, before, after, *, compare_checkpointing=False):
    read = training if action == "training" else inference
    a, b = read(before), read(after)
    if compare_checkpointing:
        if action != "training":
            raise ValueError("checkpoint policy comparison requires training records")
        for settings, metrics in (a, b):
            metrics["checkpointing"] = settings.pop("checkpointing")
    if a[0] != b[0]:
        raise ValueError(f"measurement settings differ: {a[0]} vs {b[0]}")
    reference, candidate = a[1], b[1]
    if action == "training":
        ratios = {
            "tokens_per_second_ratio": candidate["predicted_tokens_per_second"]
            / reference["predicted_tokens_per_second"]
        }
    else:
        ratios = {}
        for shape in reference:
            if "incomplete" in reference[shape] or "incomplete" in candidate[shape]:
                continue
            ratios[shape] = {
                name: candidate[shape][name]["median"]
                / reference[shape][name]["median"]
                for name in (
                    "ttft_s",
                    "prefill_tokens_s",
                    "decode_tokens_s",
                    "end_to_end_s",
                )
            }
    return {
        "workload": a[0],
        "reference": reference,
        "candidate": candidate,
        "candidate_divided_by_reference": ratios,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("training", "inference"))
    p.add_argument("reference", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--compare-checkpointing",
        action="store_true",
        help="allow an intentional change in training checkpoint policy and report both settings",
    )
    args = p.parse_args()
    report = compare(
        args.mode,
        args.reference,
        args.candidate,
        compare_checkpointing=args.compare_checkpointing,
    )
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")

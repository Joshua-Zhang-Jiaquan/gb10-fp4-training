"""Select on development data, summarize matched runs, and audit packed artifacts."""

import argparse
import csv
import json
from collections import defaultdict
from math import sqrt
from pathlib import Path
from statistics import median


def read(p):
    return json.loads(p.read_text())


def device_samples(path):
    with path.open() as f:
        records = list(csv.reader(f))[1:]
    columns = [
        (1, "pstate"),
        (2, "clock_mhz"),
        (3, "utilization_pct"),
        (4, "power_w"),
        (5, "temperature_c"),
    ]
    numeric = {}
    for index, name in columns[1:]:
        values = []
        for row in records:
            try:
                if float(row[3]) >= 90:
                    values.append(float(row[index]))
            except (ValueError, IndexError):
                continue
        if values:
            numeric[name] = {
                "samples": len(values),
                "min": min(values),
                "median": median(values),
                "max": max(values),
            }
    return numeric


def summarize(folder):
    rows = [json.loads(t) for t in (folder / "updates.jsonl").read_text().splitlines()]
    updates = [r for r in rows if r["stage"] == "update"]
    warm = [
        v["seconds"]
        for v in updates
        if v.get("graph_replay") and v.get("graph_capture_seconds") is None
    ]

    def rate(times):
        return len(times) * 2048 / sum(times)

    dev = read(folder / "live/dev.json")
    result = {
        "storage": rows[0].get("adapter_storage", "bf16"),
        "kernel": rows[0].get("adapter_kernel", "decoded"),
        "scales": rows[0].get("adapter_scales", "refit"),
        "inventory": rows[0]["adapters"],
        "warm_tokens_s": rate(warm),
        "replay_seconds": warm,
        "capture_inclusive_tokens_s": rate(
            [v["seconds"] for v in updates if v.get("graph_replay")]
        ),
        "all_update_tokens_s": rate([v["seconds"] for v in updates]),
        "peak_allocated_gib": max(v["peak_cuda_allocated_bytes"] for v in updates)
        / 2**30,
        "peak_reserved_gib": max(v["peak_cuda_reserved_bytes"] for v in updates)
        / 2**30,
        "invocation_seconds": read(folder / "invocations.jsonl")["end_to_end_seconds"],
        "stages_seconds": {
            stage: sum(v["seconds"] for v in rows if v["stage"] == stage)
            for stage in ("update", "resume_save", "merge", "save")
            if any(v["stage"] == stage for v in rows)
        },
        "losses": [v["loss"] for v in updates],
        "dev_nats": dev["nats_per_target"],
        "dev_prompt_accuracy": dev["prompt_accuracy"],
        "dev_sample_sha256": dev["sample_sha256"],
    }
    device_file = folder.parent / (folder.name + "-device.csv")
    if device_file.is_file():
        result["device_samples_utilization_at_least_90pct"] = device_samples(
            device_file
        )
    for file, field in (
        ("adapter-optimizer-timing.json", "optimizer_timing"),
        ("adapter-persistence.json", "boundary_audit"),
    ):
        if (folder / file).exists():
            result[field] = read(folder / file)
    if (folder / "bench-state.json").exists():
        result["state"] = read(folder / "bench-state.json")
    if (folder / "merged/dev.json").is_file():
        for stage in ("before", "live", "merged"):
            evaluation = read(folder / stage / "dev.json")
            result.setdefault("round_dev", {})[stage] = {
                k: evaluation[k]
                for k in ("nats_per_target", "prompt_accuracy", "sample_sha256")
            }
    return result


def freeze(root):
    names = [
        "packed-b",
        "packed-preserve",
        "abba-c1",
        "abba-c2",
        "packed-direct",
        "packed-hybrid",
    ]
    runs = {
        n: summarize(root / n)
        for n in names
        if (root / n / "invocations.jsonl").exists()
    }
    policy = min(("packed-b", "packed-preserve"), key=lambda n: runs[n]["dev_nats"])
    candidates = {
        n: v
        for n, v in runs.items()
        if v["dev_nats"] <= runs[policy]["dev_nats"]
        and v["scales"] == runs[policy]["scales"]
    }
    control = summarize(root / "control-a")["dev_nats"]
    meets_control = {n: v for n, v in candidates.items() if v["dev_nats"] <= control}
    if meets_control:
        candidates = meets_control
    kernels = {v["kernel"] for v in candidates.values()}
    kernel = max(
        sorted(kernels),
        key=lambda k: median(
            v["warm_tokens_s"] for v in candidates.values() if v["kernel"] == k
        ),
    )
    return {
        "adapter_storage": "nvfp4",
        "adapter_kernel": kernel,
        "adapter_scales": runs[policy]["scales"],
        "bf16_development_nats": control,
        "selection": "lowest-NLL decoded scale policy, then fastest arithmetic meeting both decoded and BF16 development NLL when available; final confirmation is independent",
        "training_seed": 20261128,
        "round": 1,
        "qualification_updates": 16,
        "runs": runs,
    }


def snapshot_audit(path, standalone):
    import torch

    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    total = 0
    for name, value in state["adapters"].items():
        assert set(value) == {"codes", "scales", "gain"}, name
        q, s, g = value["codes"], value["scales"], value["gain"]
        assert q.dtype == s.dtype == torch.uint8 and g.dtype == torch.float32
        assert (
            q.ndim == 3
            and q.shape[:-1] == s.shape[:-1]
            and q.size(-1) == s.size(-1) * 8
            and g.shape == (q.size(0),)
        )
        total += sum(v.numel() * v.element_size() for v in value.values())
    for entry in state["optimizer"]["moments"].values():
        assert set(entry) == {"step", "exp_avg", "exp_avg_sq"}
    count = 0
    for p in sorted(standalone.glob("*.pt")):
        shard = torch.load(p, map_location="cpu", weights_only=True, mmap=True)
        for name in shard:
            assert (
                name.split(".")[-1] not in ("a", "b")
                and "packed_a." not in name
                and "packed_b." not in name
            ), name
            count += 1
    coverage = read(standalone / "packed.json")["coverage"]
    assert (
        coverage["physical_masters"] == 693
        and coverage["represented_values"] == 26_070_385_152
    )
    assert count > 0 and total > 0
    return {
        "factors": len(state["adapters"]),
        "packed_adapter_bytes": total,
        "iteration": int(state["optimizer"]["iteration"]),
        "optimizer_moment_entries": len(state["optimizer"]["moments"]),
        "standalone_tensors_scanned": count,
        "standalone_manifest": coverage,
        "standalone_adapter_tensors": 0,
    }


def verify_remerge(root):
    import torch

    original = root / "round-packed"
    repeat = root / "remerge-packed"
    a, b = original / "packed", repeat / "packed"
    manifest = read(a / "packed.json")
    if read(b / "packed.json") != manifest:
        raise ValueError("remerged manifest differs")
    count = 0
    for group in manifest["groups"]:
        left, right = [
            torch.load(
                d / f"{group}.pt", map_location="cpu", weights_only=True, mmap=True
            )
            for d in (a, b)
        ]
        if left.keys() != right.keys():
            raise ValueError(f"remerged keys differ in {group}")
        for field, x in left.items():
            y = right[field]
            if (
                x.dtype != y.dtype
                or x.shape != y.shape
                or not torch.equal(
                    x.contiguous().reshape(-1).view(torch.uint8),
                    y.contiguous().reshape(-1).view(torch.uint8),
                )
            ):
                raise ValueError(f"remerge differs at {group}.{field}")
            count += 1
    live, merged, reloaded = [
        read(original / stage / "dev.json") for stage in ("live", "merged", "reloaded")
    ]
    other = read(repeat / "merged/dev.json")
    for field in ("documents", "prompts", "sample_sha256"):
        if merged[field] != reloaded[field] or merged[field] != other[field]:
            raise ValueError(f"standalone reload or remerge differs for {field}")
    return {
        "matched_tensor_bytes": sum(manifest["groups"].values()),
        "matched_tensors": count,
        "matched_shards": len(manifest["groups"]),
        "manifest_equal": True,
        "fresh_reload_matches": True,
        "remerge_matches": True,
        "live_dev_nats": live["nats_per_target"],
        "merged_dev_nats": merged["nats_per_target"],
        "merged_sample_sha256": merged["sample_sha256"],
    }


def layer_errors(a, b):
    import torch

    result = {}
    for step in (1, 16, 64, 128):
        x, y = [
            torch.load(
                d / "adapter-audit" / f"layer-outputs-{step}.pt", weights_only=True
            )
            for d in (a, b)
        ]
        assert x.keys() == y.keys()
        res = {}
        for name in x:
            left = torch.cat(x[name])
            right = torch.cat(y[name])
            delta = right - left
            res[name] = {
                "samples": left.numel(),
                "relative_l2": float(delta.norm() / left.norm().clamp_min(1e-20)),
                "max_abs": float(delta.abs().max()),
            }
        result[str(step)] = res
    return result


def quantization_errors(folder):
    result = {}
    for step in (1, 16, 64, 128):
        groups = defaultdict(lambda: defaultdict(float))
        for row in read(folder / "adapter-audit" / f"rounding-{step}.json"):
            key = "/".join((row["policy"], row["name"].rsplit(".", 1)[1], row["route"]))
            for field in (
                "elements",
                "update_squared_norm",
                "rounding_squared_error",
                "unchanged_codes",
                "saturated_codes",
            ):
                groups[key][field] += row[field]
        for totals in groups.values():
            n = totals["elements"]
            update = totals["update_squared_norm"]
            totals.update(
                unchanged_fraction=totals["unchanged_codes"] / n,
                saturation_fraction=totals["saturated_codes"] / n,
                rms_error=sqrt(totals["rounding_squared_error"] / n),
                relative_update_error=sqrt(totals["rounding_squared_error"] / update)
                if update
                else None,
            )
        result[str(step)] = dict(groups)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("freeze", "report", "audit", "verify-remerge"))
    for k in ("root", "out"):
        p.add_argument("--" + k, required=True, type=Path)
    args = p.parse_args()
    r = args.root
    if args.action == "freeze":
        result = freeze(r)
    elif args.action == "verify-remerge":
        result = verify_remerge(r)
    elif args.action == "audit":
        result = snapshot_audit(r / "round-packed/resume.pt", r / "round-packed/packed")
    else:
        runs = {
            f.name: summarize(f)
            for f in r.iterdir()
            if not f.name.startswith("remerge-")
            and (f / "invocations.jsonl").exists()
            and (f / "live/dev.json").exists()
            and (f / "updates.jsonl").exists()
        }
        pairs = [
            runs[n]["warm_tokens_s"]
            for n in ("final-a", "final-b", "final-b2", "final-a2")
        ]
        result = {
            "runs": runs,
            "candidate_over_control": median(pairs[1:3]) / median([pairs[0], pairs[3]]),
            "individual_speedup": [pairs[1] / pairs[0], pairs[2] / pairs[3]],
            "all_blocks_above_5pct": pairs[1] >= 1.05 * pairs[0]
            and pairs[2] >= 1.05 * pairs[3],
            "rounding_errors": quantization_errors(r / "round-packed"),
            "layer_output_errors": layer_errors(r / "round-bf16", r / "round-packed"),
        }
        rep = ("repeat-a", "repeat-b", "repeat-b2", "repeat-a2")
        if all(n in runs for n in rep):
            a1, b1, b2, a2 = [runs[n]["warm_tokens_s"] for n in rep]
            result["repeat_after_operating_shift"] = {
                "order": rep,
                "candidate_over_control": (b1 + b2) / (a1 + a2),
                "individual_speedup": [b1 / a1, b2 / a2],
                "both_above_5pct": b1 >= 1.05 * a1 and b2 >= 1.05 * a2,
            }
        if all("clean-" + fmt in runs for fmt in ("bf16", "packed")):
            result["diagnostic_parity"] = {
                fmt: {
                    "all_update_losses_match": runs["clean-" + fmt]["losses"]
                    == runs["round-" + fmt]["losses"],
                    "live_and_merged_dev_match": runs["clean-" + fmt]["round_dev"]
                    == runs["round-" + fmt]["round_dev"],
                }
                for fmt in ("bf16", "packed")
            }
        if (r / "round-decoded" / "invocations.jsonl").exists():
            result["control_to_decoded_layer_errors"] = layer_errors(
                r / "round-bf16", r / "round-decoded"
            )
            result["decoded_to_candidate_layer_errors"] = layer_errors(
                r / "round-decoded", r / "round-packed"
            )
            result["decoded_rounding_errors"] = quantization_errors(r / "round-decoded")
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")

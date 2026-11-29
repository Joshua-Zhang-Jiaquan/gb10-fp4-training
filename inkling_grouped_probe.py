"""Run CUTLASS example 79d on the measured distribution of routed token counts."""

import argparse
import json
import re
import subprocess
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory


def run(binary, shapes, check):
    cmd = [
        str(binary.resolve()),
        f"--benchmark={shapes}",
        "--alpha=1",
        "--beta=0",
        f"--iterations={1 if check else 20}",
    ]
    if not check:
        cmd.append("--no_verif")
    output = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout
    times = dict(
        re.findall(
            r"Running kernel with (Cooperative|Pingpong) kernel schedule:.*?Avg runtime\s*:\s*([0-9.eE+\-]+) ms",
            output,
            re.DOTALL,
        )
    )
    if set(times) != {"Cooperative", "Pingpong"} or (
        check and output.count("Disposition: Passed") != 2
    ):
        raise RuntimeError(
            "missing benchmark timings or verification failure:\n" + output[-1600:]
        )
    return {schedule: float(ms) for schedule, ms in times.items()}


def main(args):
    route = json.loads(args.route.read_text())["median_prefill_route"]
    counts = route["counts"]
    if not counts or min(counts) < 0 or max(counts) == 0:
        raise ValueError(
            "expected nonnegative expert counts and at least one assignment"
        )
    # Example 79d already rounds every extent to a 128-bit TMA alignment (32 FP4 values).
    lengths = {
        "uniform": [max(counts)] * len(counts),
        "ragged": [n for n in counts if n],
    }
    rows = {}
    trials = []
    with TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        smoke = tmp / "smoke.txt"
        smoke.write_text("0 32x128x128\n1 64x128x128\n")
        run(args.binary, smoke, check=True)
        for label, sizes in lengths.items():
            rows[label] = sum((n + 31) // 32 * 32 for n in sizes)
            (tmp / label).write_text(
                "".join(
                    f"{i} {n}x{route['n']}x{route['k']}\n" for i, n in enumerate(sizes)
                )
            )
        for repeat in range(4):
            for label in (
                ("uniform", "ragged") if repeat % 2 == 0 else ("ragged", "uniform")
            ):
                times = run(args.binary, tmp / label, check=False)
                trials.append(
                    {"policy": label, "repeat": repeat + 1, "milliseconds": times}
                )
    medians = {
        schedule: {
            label: median(
                r["milliseconds"][schedule] for r in trials if r["policy"] == label
            )
            for label in lengths
        }
        for schedule in ("Cooperative", "Pingpong")
    }
    return {
        "upstream": "NVIDIA CUTLASS v4.3.5 example 79d, FP4 output epilogue",
        "tensors": "vendor-generated data on the recorded gate/up shapes",
        "small_host_reference_passed_both_schedules": True,
        "route": route,
        "active_assignments": sum(counts),
        "rounded_rows": rows,
        "trials": trials,
        "median_ms": medians,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("binary", "route", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    args = p.parse_args()
    result = main(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")

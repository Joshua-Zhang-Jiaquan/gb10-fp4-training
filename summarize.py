"""Summarize the paired three-round experiment from trainer-emitted measurements."""

import argparse
import json
import math
from pathlib import Path
from statistics import median


def summarize(folder):
    records = [
        json.loads(line) for line in (folder / "metrics.jsonl").read_text().splitlines()
    ]

    def one(name, round_id=None):
        found = [
            r
            for r in records
            if r["event"] == name and (round_id is None or r.get("round") == round_id)
        ]
        if len(found) != 1:
            raise ValueError(
                f"{name}, round {round_id}: expected one record, found {len(found)}"
            )
        return found[0]

    rounds = []
    steady = []
    for i in range(1, 4):
        steps = [r for r in records if r["event"] == "step" and r["round"] == i]
        assert [r["step"] for r in steps] == list(range(1, 129))
        assert all(math.isfinite(r["loss"]) and r["tokens_s"] > 0 for r in steps)
        pre, post = one("premerge", i), one("postmerge", i)
        assert abs(post["loss"] - pre["loss"] - post["delta"]) < 1e-9
        loads = post["expert_assignments"]
        assert len(loads) == 40 and sum(loads) == 4096 * 32 * 8
        rates = [s["tokens_s"] for s in steps if s["step"] > 5]
        steady.extend(rates)
        packed = [
            r for r in records if r["event"] == "packed_updates" and r["round"] == i
        ]
        rounds.append(
            dict(
                round=i,
                steps=len(steps),
                premerge_loss=pre["loss"],
                postmerge_loss=post["loss"],
                merge_loss_delta=post["delta"],
                postmerge_perplexity=post["ppl"],
                top8_overlap=post["top8_overlap"],
                validation_expert_assignments=loads,
                peak_allocated_bytes=post["peak_bytes"],
                steady_tokens_per_s=median(rates),
                packed_code_fraction_changed=packed[0]["fraction"] if packed else None,
            )
        )
    return dict(
        initial_loss=one("baseline")["loss"],
        token_targets=3 * 128 * 2048,
        steady_tokens_per_s=median(steady),
        rounds=rounds,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("nvfp4", type=Path)
    p.add_argument("bf16", type=Path)
    args = p.parse_args()
    fp = summarize(args.nvfp4)
    bf = summarize(args.bf16)
    trace = json.loads((args.nvfp4 / "native-trace.json").read_text())
    assert trace and all(x["elapsed_ms"] > 0 for x in trace)
    print(
        json.dumps(
            dict(
                nvfp4=fp,
                bf16=bf,
                timing="Median optimizer-step tokens/s after the first five steps of each round. Excludes merge and evaluation.",
                speed_ratio=fp["steady_tokens_per_s"] / bf["steady_tokens_per_s"],
                final_loss_gap=fp["rounds"][-1]["postmerge_loss"]
                - bf["rounds"][-1]["postmerge_loss"],
                traced_native_launches=len(trace),
            ),
            indent=2,
        )
    )

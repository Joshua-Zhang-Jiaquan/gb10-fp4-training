"""Report document-paired loss changes from conversion, training and FP4 merges."""

import argparse
import json
import math
from pathlib import Path

from inkling_eval import paired_change


def read(folder, split):
    result = json.loads((folder / f"{split}.json").read_text())
    if result["split"] != split:
        raise ValueError(f"wrong split in {folder}")
    n = sum(row["n"] for row in result["documents"])
    loss = sum(row["nll_sum"] for row in result["documents"]) / n
    if not math.isclose(loss, result["nats_per_target"], abs_tol=1e-9):
        raise ValueError(f"inconsistent target-level loss in {folder}")
    return result


def score(result):
    prompts = result["prompts"]
    return {
        "nats_per_target": result["nats_per_target"],
        "perplexity": math.exp(result["nats_per_target"]),
        "documents": len(result["documents"]),
        "predicted_tokens": sum(row["n"] for row in result["documents"]),
        "prompts_correct": sum(p["predicted"] == p["expected"] for p in prompts),
        "prompts_total": len(prompts),
    }


def delta(before, after):
    effect = paired_change(before, after)
    return {
        "nats_per_target": effect["nats_after_minus_before"],
        "paired_document_95ci": effect["paired_doc_95ci"],
    }


def report(release, initial, rounds, split):
    source = read(release, split)
    packed = read(initial, split)
    result = {
        "split": split,
        "reference": score(source),
        "initial": score(packed),
        "conversion_cost": delta(source, packed),
        "rounds": [],
    }
    base = packed
    for number, (live_dir, merged_dir) in enumerate(rounds, start=1):
        live = read(live_dir, split)
        merged = read(merged_dir, split)
        learn = delta(live, base)
        retained = delta(merged, base)
        result["rounds"].append(
            {
                "round": number,
                "live": score(live),
                "merged": score(merged),
                "learning_gain": learn,
                "merge_cost": delta(live, merged),
                "retained_gain": retained,
                "cumulative_gain_from_initial": delta(merged, packed),
                "merged_loss_minus_reference": delta(source, merged),
                "retained_fraction_of_live_gain": retained["nats_per_target"]
                / learn["nats_per_target"]
                if learn["nats_per_target"] > 0
                else None,
            }
        )
        base = merged
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official", type=Path, required=True)
    parser.add_argument("--initial", type=Path, required=True)
    parser.add_argument(
        "--round",
        dest="rounds",
        nargs=2,
        action="append",
        type=Path,
        metavar=("LIVE_DIR", "MERGED_DIR"),
        required=True,
    )
    parser.add_argument("--split", choices=("dev", "test"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = report(args.official, args.initial, args.rounds, args.split)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")

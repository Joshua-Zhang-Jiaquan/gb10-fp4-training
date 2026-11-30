"""Time and compare every derived native input-gradient operand in a packed Inkling model."""

import argparse
import json
import time
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import torch

from inkling_model import load_packed
from inkling_weights import InklingProjection


@torch.no_grad()
def compare(model_dir):
    model, _ = load_packed(model_dir)
    totals = Counter()
    trials = []
    for name, layer in model.named_modules():
        if not isinstance(layer, InklingProjection):
            continue
        master = layer.master
        products, times = {}, {}
        for mode in (False, True) if len(trials) % 2 == 0 else (True, False):
            master._clear_derived()
            with patch("inkling_weights.USE_NATIVE_TRANSPOSE", mode):
                torch.cuda.synchronize()
                start = time.perf_counter()
                q, s, _ = master.operands(True)
                torch.cuda.synchronize()
                key = "native" if mode else "reference"
                times[key] = time.perf_counter() - start
                products[key] = q, s
        codes, scales = (
            torch.equal(a, b)
            for a, b in zip(products["reference"], products["native"], strict=True)
        )
        trials.append(
            {
                "name": name,
                "shape": list(q.shape),
                "code_bytes": q.numel(),
                "scale_bytes": s.numel(),
                "codes_exact": codes,
                "scales_exact": scales,
                "seconds": times,
            }
        )
        totals.update(times)
        master._clear_derived()
        del q, s, products
    if not trials:
        raise ValueError("no packed projections found")
    return {
        "matrices": len(trials),
        "code_and_scale_bytes_compared": sum(
            t["code_bytes"] + t["scale_bytes"] for t in trials
        ),
        "all_exact": all(t["codes_exact"] and t["scales_exact"] for t in trials),
        "total_seconds": dict(totals),
        "trials": trials,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = compare(args.model)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    if not result["all_exact"]:
        raise RuntimeError("a cached transpose changed its FP4 codes or block scales")

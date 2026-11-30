"""Compare serial rank-16 expansion schedules on real expert training operands."""

import argparse
import json
from functools import partial
from pathlib import Path
from statistics import median
from unittest.mock import patch

import numpy as np
import torch

import inkling_tile_epilogue as epilogue
from inkling_batched_pointer_probe import measure_methods
from inkling_eval import load_live_adapters
from inkling_expert_graph import collect_routes
from inkling_model import load_packed


def run(args):
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory = False
    torch.manual_seed(2184)
    model, _ = load_packed(args.model)
    load_live_adapters(model, args.model, args.adapters)
    expert = model.model.layers[args.layer].mlp.experts
    data = np.load(args.data / "train.npy", mmap_mode="r")
    rows = torch.tensor(data[:8, :-1], device="cuda", dtype=torch.long)
    routes = collect_routes(model, expert, rows.split(4))
    direct = epilogue.expand_active
    records = []

    def measure(middle, weight, owners, source, rows, base=None, factor=1.0, **kw):
        def trial(bm, bn, relayout):
            w = weight.mT.contiguous().mT if relayout else weight
            return direct(
                middle, w, owners, source, rows, base, factor, bm=bm, bn=bn, serial=True
            )

        configs = [
            (m, n, r)
            for m, n in (
                (8, 64),
                (8, 256),
                (16, 64),
                (16, 128),
                (16, 256),
                (32, 64),
                (32, 128),
                (32, 256),
                (64, 64),
                (64, 128),
            )
            for r in ([False, True] if weight.stride(1) != 1 else [False])
        ]

        methods = {
            f"{m}x{n}" + ("-transpose" if r else ""): partial(trial, m, n, r)
            for m, n, r in configs
        }
        ref = methods["32x128"]()
        for fn in methods.values():
            torch.testing.assert_close(fn(), ref, atol=0, rtol=0)
        samples = measure_methods(methods)
        records.append(
            {
                "direction": "dx" if base is None else "forward",
                "width": weight.size(1),
                "rows": rows,
                "base_stride": None if base is None else list(base.stride()),
                "weight_stride": list(weight.stride()),
                "all_elements_equal": True,
                "timings": {
                    n: {"median_ms": median(v), "samples_ms": v}
                    for n, v in samples.items()
                },
            }
        )
        return ref

    with patch.object(epilogue, "expand_active", measure):
        for x, ids, gains in routes:
            x.requires_grad_()
            gains.requires_grad_()
            y = expert(x, ids, gains)
            torch.autograd.grad(y, (x, gains), torch.randn_like(y))
    if len(records) != 8:
        raise RuntimeError("expected four expansion calls per route")
    return {"layer": args.layer, "calls": records}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("model", "adapters", "data", "out"):
        p.add_argument("--" + k, required=True, type=Path)
    p.add_argument("--layer", type=int, default=11)
    args = p.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(run(args), indent=2, allow_nan=False) + "\n")

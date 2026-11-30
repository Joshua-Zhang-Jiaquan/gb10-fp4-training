"""Time stable expert ordering and its inverse on two actual layer routes."""

import argparse
import json
from functools import partial
from pathlib import Path
from statistics import median

import numpy as np
import torch
import triton
import triton.language as tl

from inkling_batched_pointer_probe import measure_methods
from inkling_expert_graph import collect_routes
from inkling_grouped import inverse_permutation
from inkling_model import load_packed


@triton.jit
def _invert(order, out, rows: tl.constexpr, block: tl.constexpr):
    i = tl.program_id(0) * block + tl.arange(0, block)
    target = tl.load(order + i, i < rows, 0)
    tl.store(out + target, i, i < rows)


def ordered(ids, experts, narrow, direct):
    keys = ids.flatten().to(torch.uint8) if narrow else ids.flatten()
    groups, order = keys.sort(stable=True)
    ends = torch.searchsorted(
        groups,
        torch.arange(experts, device=ids.device, dtype=groups.dtype),
        right=True,
        out_int32=True,
    )
    if direct:
        inverse = torch.empty_like(order)
        _invert[(triton.cdiv(order.numel(), 256),)](order, inverse, order.numel(), 256)
    else:
        inverse = inverse_permutation(order)
    return order, ends, inverse


def run(model_path, data_path, layer):
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory = False
    net, _ = load_packed(model_path)
    expert = net.model.layers[layer].mlp.experts
    if not 1 <= expert.count <= 255:
        raise ValueError("this byte-key probe requires 1 to 255 experts")
    data = np.load(data_path / "train.npy", mmap_mode="r")
    tokens = torch.tensor(data[:8, :-1], device="cuda", dtype=torch.long)
    with torch.no_grad():
        samples = collect_routes(net, expert, tokens.split(4))
    result = []
    for _, ids, _ in samples:
        methods = {
            label: partial(ordered, ids, expert.count, narrow, direct)
            for label, narrow, direct in (
                ("reference", False, False),
                ("direct inverse", False, True),
                ("byte sort", True, False),
                ("both", True, True),
            )
        }
        ref = methods["reference"]()
        for fn in methods.values():
            for actual, expected in zip(fn(), ref, strict=True):
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        timings = measure_methods(methods)
        result.append(
            {
                "assignments": ids.numel(),
                "experts": expert.count,
                "equal_order_ends_inverse": True,
                "trials": {
                    k: {"median_ms": median(v), "samples_ms": v}
                    for k, v in timings.items()
                },
            }
        )
    return {"layer": layer, "routes": result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("model", "data", "out"):
        parser.add_argument("--" + k, required=True, type=Path)
    parser.add_argument("--layer", type=int, default=11)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(run(args.model, args.data, args.layer), indent=2, allow_nan=False)
        + "\n"
    )

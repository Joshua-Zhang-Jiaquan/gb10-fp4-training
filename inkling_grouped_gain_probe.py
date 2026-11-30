"""Compare grouped NVFP4 epilogues on routed forward and input-gradient operands."""

import argparse
import json
import os
from functools import partial
from pathlib import Path
from statistics import median
from unittest.mock import patch

import numpy as np
import torch

import inkling_grouped as grouped
import inkling_weights as weights
from inkling_batched_pointer_probe import measure_methods
from inkling_model import InklingExperts, add_adapters, load_packed


def capture(model_path, data):
    model, _ = load_packed(model_path)
    torch.manual_seed(20261129)
    add_adapters(model)
    model.train()
    expert = next(m for m in model.modules() if isinstance(m, InklingExperts))
    args = []

    class Captured(Exception):
        pass

    def save_inputs(_, inputs):
        args.extend(v.detach() for v in inputs)
        raise Captured

    hook = expert.register_forward_pre_hook(save_inputs)
    ids = torch.tensor(
        np.load(data / "train.npy", mmap_mode="r")[:4, :-1],
        device="cuda",
        dtype=torch.long,
    )
    try:
        with torch.no_grad():
            model.model(input_ids=ids, use_cache=False)
    except Captured:
        pass
    finally:
        hook.remove()
    original = grouped.product
    cases = {}

    def record(x, ends, master, transpose, packed=None):
        name = ("up" if master is expert.up.master else "down") + (
            "_dx" if transpose else "_forward"
        )
        cases[name] = x.detach(), ends.detach(), master, transpose
        return original(x, ends, master, transpose, packed)

    with patch.object(grouped, "product", record):
        x, indices, weights = args
        x.requires_grad_()
        y = expert(x, indices, weights)
        torch.autograd.grad(y, x, torch.randn_like(y))
    if set(cases) != {"up_forward", "down_forward", "up_dx", "down_dx"}:
        raise RuntimeError(f"missing routed expert operands: {list(cases)}")
    return cases


def compare(cases, modes):
    def run(mode, operands):
        os.environ["INKLING_GROUPED_KERNEL"] = mode
        return grouped.product(*operands)

    reports = {}
    for case, operands in cases.items():
        x, ends, _, _ = operands
        reference = run("cooperative", operands)
        if not reference.isfinite().all():
            raise ValueError("nonfinite reference output")
        methods = {name: partial(run, name, operands) for name in modes}
        timings = measure_methods(methods)
        matched = {}
        for mode, fn in methods.items():
            actual = fn()
            matched[mode] = {
                "different_values": int((actual != reference).sum()),
                "different_bits": int(
                    (actual.view(torch.int16) != reference.view(torch.int16)).sum()
                ),
                "max_abs": (actual.float() - reference.float()).abs().max().item(),
                "median_ms": median(timings[mode]),
                "samples_ms": timings[mode],
            }
        reports[case] = {
            "input": list(x.shape),
            "output": list(reference.shape),
            "expert_counts": ends.diff(prepend=ends.new_zeros(1)).tolist(),
            "results": matched,
        }
    return reports


def compare_packing(cases):
    def pack(x, enabled):
        with patch.object(weights, "USE_REGISTER_PACK", enabled):
            return weights.token_operands(x.unsqueeze(0))

    reports = {}
    for name, (x, *_rest) in cases.items():
        methods = {
            k: partial(pack, x, enabled)
            for k, enabled in (("previous", False), ("register", True))
        }
        (q, s, _), g = methods["previous"]()
        (cq, cs, _), cg = methods["register"]()
        same = all(torch.equal(a, b) for a, b in ((q, cq), (s, cs), (g, cg)))
        if not same:
            raise AssertionError(f"{name} changed packed activations")
        samples = measure_methods(methods)
        reports[name] = {
            "input": list(x.shape),
            "identical_payload_scales_gains": same,
            "compared_bytes": q.nbytes + s.nbytes + g.nbytes,
            "samples_ms": samples,
            "median_ms": {k: median(t) for k, t in samples.items()},
        }
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "data", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--kernels", nargs="+", default=["cooperative", "row-gain"])
    parser.add_argument(
        "--packing",
        action="store_true",
        help="compare the two activation packers on the captured inputs",
    )
    args = parser.parse_args()
    torch.use_deterministic_algorithms(True)
    with patch.dict(os.environ, INKLING_GROUPED_KERNEL="cooperative"):
        cases = capture(args.model, args.data)
        report = (
            compare_packing(cases) if args.packing else compare(cases, args.kernels)
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")

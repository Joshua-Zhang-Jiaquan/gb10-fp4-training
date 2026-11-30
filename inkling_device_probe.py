"""Compare serial tiled and device-scheduled expert LoRA on two real routes."""

import argparse
import json
from pathlib import Path
from statistics import median

import numpy as np
import torch

from inkling_eval import load_live_adapters
from inkling_expert_graph import collect_routes
from inkling_model import load_packed


def run(args):
    torch.manual_seed(235)
    torch.use_deterministic_algorithms(True)
    model, _ = load_packed(args.model)
    load_live_adapters(model, args.model, args.adapters)
    expert = model.model.layers[args.layer].mlp.experts
    ids = torch.tensor(
        np.load(args.data / "train.npy", mmap_mode="r")[:8, :-1],
        device="cuda",
        dtype=torch.long,
    )
    samples = collect_routes(model, expert, ids.split(4))
    del model
    report = []
    for x, route, weights in samples:
        report.append(compare_route(expert, x, route, weights))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps({"layer": args.layer, "routes": report}, indent=2) + "\n"
    )


def compare_route(expert, x, route, weights):
    x.requires_grad_()
    weights.requires_grad_()
    dy = torch.randn_like(x)
    params = (x, weights, expert.up.a, expert.up.b, expert.down.a, expert.down.b)

    def trial():
        y = expert(x, route, weights)
        return (y.detach(), *torch.autograd.grad(y, params, dy))

    expert.tiled_adapter = "serial"
    expected = trial()
    expert.tiled_adapter = "device"
    actual = trial()
    stats = {}
    for k, a, b in zip(
        ("output", "dx", "router_grad", "up_a", "up_b", "down_a", "down_b"),
        actual,
        expected,
        strict=True,
    ):
        d = a.float() - b.float()
        stats[k] = {
            "different": int((a != b).sum()),
            "elements": a.numel(),
            "max_abs": d.abs().max().item(),
            "relative_l2": (d.norm() / b.float().norm().clamp_min(1e-30)).item(),
        }
    times = {"serial": [], "device": []}
    for i in range(7):
        for backend in list(times) if i % 2 == 0 else reversed(times):
            expert.tiled_adapter = backend
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            trial()
            end.record()
            end.synchronize()
            times[backend].append(start.elapsed_time(end))
    return {
        "assignments": route.numel(),
        "comparison": stats,
        "ms": times,
        "median_ms": {k: median(v) for k, v in times.items()},
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("model", "adapters", "data", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--layer", type=int, default=11)
    run(p.parse_args())

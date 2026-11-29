"""Compare expert activation padding policies on actual routed WikiText inputs."""

import argparse
import json
import time
from pathlib import Path
from statistics import median

import numpy as np
import torch

from inkling_model import load_packed
from inkling_weights import InklingProjection


def benchmark_layer(model, captured, pos):
    ratio, layer, x, ids, weights = captured
    expert = model.model.layers[layer].mlp.experts
    for key in ("up", "down"):
        original = getattr(expert, key)
        adapter = InklingProjection(original.master, original.rows, 16, 32)
        with torch.no_grad():
            adapter.b.normal_(0, 0.001)
        setattr(expert, key, adapter)
    x = x.detach().requires_grad_()
    weights = weights.detach().requires_grad_()
    target = torch.randn_like(x)
    params = (x, weights, expert.up.a, expert.up.b, expert.down.a, expert.down.b)

    def step(compact):
        expert.compact_activation = compact
        y = expert(x, ids, weights)
        return y.detach(), *torch.autograd.grad(y, params, grad_outputs=target)

    prior = step(False)
    new = step(True)
    checks = [
        {
            "exact": torch.equal(a, b),
            "max_abs": float((a.float() - b.float()).abs().max()),
        }
        for a, b in zip(prior, new, strict=True)
    ]
    if not all(c["exact"] for c in checks):
        raise RuntimeError(f"compact activation mismatch: {checks}")
    del prior, new
    trials = []
    for i in range(5):
        for enabled in (False, True) if i % 2 == 0 else (True, False):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            start = time.perf_counter()
            out = step(enabled)
            torch.cuda.synchronize()
            seconds = time.perf_counter() - start
            trials.append(
                {
                    "compact": enabled,
                    "seconds": seconds,
                    "extra_peak_bytes": torch.cuda.max_memory_allocated() - base,
                }
            )
            del out
    med = {
        flag: median(t["seconds"] for t in trials if t["compact"] == flag)
        for flag in (False, True)
    }
    result = {
        "physical_layer": layer,
        "execution": pos,
        "padding_ratio": ratio,
        "exact_output_and_gradients": checks,
        "trials": trials,
        "median_s": med,
        "speedup": med[False] / med[True],
    }
    print(
        json.dumps(
            {k: result[k] for k in ("physical_layer", "padding_ratio", "speedup")}
        ),
        flush=True,
    )

    return result


def measure(args):
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(1999)
    model, _ = load_packed(args.model)
    tokens = torch.tensor(
        np.load(args.data / "train.npy")[0, :-1], device="cuda", dtype=torch.long
    )[None]
    captured = []

    def observer(layer):
        def record(module, values):
            x, ids, weights = values
            capacity = int(torch.bincount(ids.flatten(), minlength=module.count).max())
            captured.append(
                (
                    capacity * module.count / ids.numel(),
                    layer,
                    x.detach(),
                    ids.detach(),
                    weights.detach(),
                )
            )

        return record

    hooks = [
        block.mlp.experts.register_forward_pre_hook(observer(i))
        for i, block in enumerate(model.model.layers)
    ]
    with torch.no_grad():
        model(tokens, use_cache=False, logits_to_keep=1)
    for hook in hooks:
        hook.remove()
    ranked = sorted(range(len(captured)), key=lambda i: captured[i][0])
    selected = [ranked[0], ranked[len(ranked) // 2], ranked[-1]]
    results = [benchmark_layer(model, captured[pos], pos) for pos in selected]
    args.out.write_text(
        json.dumps(
            {
                "input_source": "first pinned 512-position training row, untrained packed model and seeded probe adapters",
                "padding_ratios_per_execution": [r[0] for r in captured],
                "results": results,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "data", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    measure(p.parse_args())

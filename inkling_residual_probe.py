"""Compare block residual attention implementations on actual Inkling states."""

import argparse
import json
import time
from pathlib import Path
from statistics import median

import numpy as np
import torch
from torch.nn import functional as F

from inkling_eval import load_live_adapters
from inkling_model import load_packed
from inkling_residual import JoinedNorm, ResidualAttention


def capture(args):
    model, _ = load_packed(args.model)
    load_live_adapters(model, args.model, args.adapters)
    module = model.model.layers[args.layer].attention_input
    values = []

    class Captured(Exception):
        pass

    def hook(_, inputs):
        values.extend(t.detach() for t in inputs)
        raise Captured

    handle = module.register_forward_pre_hook(hook)
    tokens = torch.tensor(
        np.load(args.data / "train.npy", mmap_mode="r")[:4, :-1],
        device="cuda",
        dtype=torch.long,
    )
    try:
        with torch.no_grad():
            model.model(input_ids=tokens, use_cache=False)
    except Captured:
        pass
    finally:
        handle.remove()
    if len(values) != 2:
        raise RuntimeError("block residual inputs were not captured")
    return module, *values


def run(args):
    torch.manual_seed(231)
    torch.use_deterministic_algorithms(True)
    module, blocks, partial = capture(args)
    blocks.requires_grad_()
    partial.requires_grad_()
    query = module.query.detach().float().reshape(-1, partial.size(-1))
    scale = partial.size(-1) ** -0.5

    def reference():
        return torch.stack(module(blocks, partial), dim=-2)

    def relative(a, b):
        return {
            "exact": torch.equal(a, b),
            "max_abs": (a - b).abs().max().item(),
            "relative_l2": ((a - b).norm() / b.norm().clamp_min(1e-30)).item(),
        }

    def core(states, q, shared=False):
        if shared:
            scores = F.linear(states, q).transpose(-1, -2)
        else:
            scores = torch.matmul(
                q.expand(*states.shape[:-2], -1, -1), states.transpose(-1, -2)
            )
        p = (scores * scale).softmax(-1)
        return torch.matmul(p, states)

    def normalized():
        return module.norm(torch.cat((blocks, partial.unsqueeze(-2)), dim=-2).float())

    variants = {
        "reference": reference,
        "direct": lambda: ResidualAttention.apply(
            blocks, partial, query, module.norm.eps, "direct"
        ),
        "block": lambda: ResidualAttention.apply(
            blocks, partial, query, module.norm.eps, "block"
        ),
        "mix": lambda: ResidualAttention.apply(
            blocks, partial, query, module.norm.eps, "mix"
        ),
        "remat": lambda: ResidualAttention.apply(
            blocks, partial, query, module.norm.eps
        ),
        "joined_norm": lambda: core(
            JoinedNorm.apply(blocks, partial, module.norm.eps), query
        ),
        "shared_query": lambda: core(normalized(), query, True),
    }
    if args.compile:
        compiled = torch.compile(core, fullgraph=True, dynamic=False)
        variants["compiled_core"] = lambda: compiled(normalized(), query)

        def full(blocks, partial, query):
            states = torch.cat((blocks, partial.unsqueeze(-2)), dim=-2).float()
            states = states * torch.rsqrt(
                states.square().mean(-1, keepdim=True) + module.norm.eps
            )
            return core(states, query)

        fused = torch.compile(full, fullgraph=True, dynamic=False)
        variants["compiled_full"] = lambda: fused(blocks, partial, query)
    dy = torch.randn_like(reference())

    def trial(fn):
        y = fn()
        if fn is not reference:
            # Match the released attention transpose, contiguous output and
            # residual module's unbind followed by the harness stack.
            y = torch.stack(
                y.transpose(1, 2).contiguous().transpose(1, 2).unbind(-2), dim=-2
            )
        return (y.detach(), *torch.autograd.grad(y, (blocks, partial), dy))

    expected = trial(reference)
    results = {}
    payload = {
        "layer": args.layer,
        "block_shape": list(blocks.shape),
        "queries": len(query),
        "variants": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for name, fn in variants.items():
        torch.cuda.synchronize()
        start = time.perf_counter()
        try:
            current = trial(fn)
            torch.cuda.synchronize()
        except RuntimeError as exc:
            results[name] = {"error": str(exc)}
            continue
        results[name] = {
            "first_invocation_s": time.perf_counter() - start,
            "comparison": {
                k: relative(a, b)
                for k, a, b in zip(
                    ("output", "blocks_grad", "partial_grad"),
                    current,
                    expected,
                    strict=True,
                )
            },
            "ms": [],
        }
        args.out.write_text(json.dumps(payload, indent=2) + "\n")
    names = [k for k, r in results.items() if "ms" in r]
    for i in range(7):
        for name in names if i % 2 == 0 else reversed(names):
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            trial(variants[name])
            end.record()
            end.synchronize()
            results[name]["ms"].append(start.elapsed_time(end))
    for name in names:
        results[name]["median_ms"] = median(results[name]["ms"])
    args.out.write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("model", "adapters", "data", "out"):
        p.add_argument("--" + k, required=True, type=Path)
    p.add_argument("--layer", default=11, type=int)
    p.add_argument("--compile", action="store_true")
    run(p.parse_args())

"""Replay one full-width expert layer on two observed routes using a CUDA Graph."""

import argparse
import hashlib
import json
import time
from pathlib import Path
from statistics import median

import numpy as np
import torch

from inkling_eval import load_live_adapters
from inkling_model import load_packed


def collect_routes(model, expert, token_batches):
    samples = []

    class Captured(Exception):
        pass

    def save(_, inputs):
        samples.append(tuple(t.detach().clone() for t in inputs))
        raise Captured

    hook = expert.register_forward_pre_hook(save)
    try:
        with torch.no_grad():
            for ids in token_batches:
                try:
                    model.model(input_ids=ids, use_cache=False)
                except Captured:
                    continue
                raise ValueError("expert did not execute")
    finally:
        hook.remove()
    return samples


def run(args):
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(1228)
    model, _ = load_packed(args.model)
    load_live_adapters(model, args.model, args.adapters)
    expert = model.model.layers[args.layer].mlp.experts
    if not expert.grouped_products:
        raise ValueError("graph probe requires INKLING_GROUPED_EXPERTS=1")
    data = np.load(args.data / "train.npy", mmap_mode="r")
    if len(data) < args.batch * 2:
        raise ValueError("two distinct full batches required")
    tokens = torch.tensor(
        data[: 2 * args.batch, :-1].copy(), device="cuda", dtype=torch.long
    )
    samples = collect_routes(model, expert, tokens.split(args.batch))
    del model
    x, ids, weights = (t.clone() for t in samples[0])
    x.requires_grad_()
    weights.requires_grad_()
    dy = torch.randn_like(x)
    params = (x, weights, expert.up.a, expert.up.b, expert.down.a, expert.down.b)

    def eager():
        y = expert(x, ids, weights)
        return (y, *torch.autograd.grad(y, params, dy))

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        for _ in range(3):
            eager()
        stream.synchronize()
        started = time.perf_counter()
        with torch.cuda.graph(graph, stream=stream):
            outputs = eager()
        graph.replay()
        stream.synchronize()
        capture_s = time.perf_counter() - started
        trials = []
        for tensors in samples:
            with torch.no_grad():
                for dst, src in zip((x, ids, weights), tensors, strict=True):
                    dst.copy_(src)
            reference = eager()
            graph.replay()
            exact = [
                torch.equal(y, ref) for y, ref in zip(outputs, reference, strict=True)
            ]
            times = {"eager": [], "graph": []}
            for i in range(args.repeats):
                for name in ("eager", "graph") if i % 2 == 0 else ("graph", "eager"):
                    stream.synchronize()
                    start = time.perf_counter()
                    for _ in range(args.iterations):
                        if name == "eager":
                            eager()
                        else:
                            graph.replay()
                    stream.synchronize()
                    times[name].append(
                        (time.perf_counter() - start) * 1000 / args.iterations
                    )
            names = (
                "output",
                "input_grad",
                "router_weight_grad",
                "up_a_grad",
                "up_b_grad",
                "down_a_grad",
                "down_b_grad",
            )
            trials.append(
                {
                    "counts": ids.flatten()
                    .bincount(minlength=expert.count)
                    .cpu()
                    .tolist(),
                    "exact": dict(zip(names, exact, strict=True)),
                    "milliseconds": times,
                    "speedup": median(times["eager"]) / median(times["graph"]),
                }
            )
    result = {
        "layer": args.layer,
        "input_shape": list(x.shape),
        "expert_top_k": ids.size(-1),
        "tokens_sha256": hashlib.sha256(tokens.cpu().numpy().tobytes()).hexdigest(),
        "captured_seconds_including_first_replay": capture_s,
        "tiled_adapter": expert.tiled_adapter,
        "fused_swiglu": expert.fused_swiglu,
        "iterations_per_sample": args.iterations,
        "trials": trials,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    if not all(all(t["exact"].values()) for t in trials):
        raise RuntimeError("graph replay changed the expert output or gradients")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "data", "adapters", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--layer", type=int, default=11)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=3)
    args = parser.parse_args()
    if min(args.repeats, args.iterations, args.batch) < 1:
        parser.error("batch, repeats and iterations must be positive")
    run(args)

"""Time active expert rows from real Inkling training prompts on one GPU."""

import argparse
import json
from pathlib import Path
from statistics import median

import numpy as np
import torch

from inkling_adapter import SegmentedLinear
from inkling_grouped import adapter_tiles, product, tiled_adapter
from inkling_model import add_adapters, load_packed
from inkling_weights import token_operands


def measure(fn, repeats):
    fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(repeats):
        start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        fn()
        stop.record()
        stop.synchronize()
        times.append(start.elapsed_time(stop))
    return {"median_ms": median(times), "samples_ms": times}


def benchmark(args):
    torch.manual_seed(123)
    torch.use_deterministic_algorithms(True)
    model, _ = load_packed(args.model)
    add_adapters(model)
    expert = model.model.layers[args.layer].mlp.experts
    captured = []

    def capture(module, inputs):
        if not captured:
            captured.extend(t.detach() for t in inputs)

    handle = expert.register_forward_pre_hook(capture)
    data = np.load(args.data / "train.npy", mmap_mode="r")
    rows = torch.tensor(data[:4, :-1], device="cuda", dtype=torch.long)
    with torch.no_grad():
        model(rows, use_cache=False, logits_to_keep=1)
    handle.remove()
    x, indices, weights = captured
    ids, order = indices.flatten().sort(stable=True)
    ends = torch.searchsorted(
        ids, torch.arange(expert.count, device=x.device), right=True, out_int32=True
    )
    inputs = x.index_select(0, order // indices.shape[1]).requires_grad_()
    layer = expert.up
    dy = torch.randn(len(inputs), layer.rows, dtype=x.dtype, device=x.device)
    with torch.no_grad():
        layer.b.normal_(0, 0.001)
    out = {
        "layer": args.layer,
        "tokens": len(x),
        "top_k": indices.shape[1],
        "counts": ids.bincount(minlength=expert.count).tolist(),
        "seed": 123,
        "projection_shape": [layer.rows, inputs.shape[1]],
        "torch": torch.__version__,
    }
    out["pack"] = measure(lambda: token_operands(inputs[None]), args.repeats)
    out["base_forward"] = measure(
        lambda: product(inputs, ends, layer.master, False), args.repeats
    )
    out["base_dx"] = measure(
        lambda: product(dy, ends, layer.master, True), args.repeats
    )
    tiles = adapter_tiles(ids, ends)
    for backend in ("torch_grouped", "segmented", "tiled_bmm", "tiled_fp32"):

        def linear(values, w, backend=backend):
            if backend == "segmented":
                return SegmentedLinear.apply(values, w, ends)
            return torch._grouped_mm(values, w.transpose(1, 2), offs=ends)

        def adapter(backend=backend):
            if backend.startswith("tiled"):
                return tiled_adapter(
                    layer, inputs, tiles, fp32_grad=backend == "tiled_fp32"
                )
            return linear(linear(inputs, layer.a), layer.b)

        def adapter_grad():
            return torch.autograd.grad(adapter(), (inputs, layer.a, layer.b), dy)

        expert.grouped_products = True
        expert.segmented_adapter = backend == "segmented"
        expert.tiled_adapter = {"tiled_bmm": "bf16", "tiled_fp32": "fp32"}.get(backend)

        def expert_grad():
            tokens = x.detach().requires_grad_()
            gains = weights.detach().requires_grad_()
            result = expert(tokens, indices, gains)
            return torch.autograd.grad(
                result,
                (tokens, gains, expert.up.a, expert.up.b, expert.down.a, expert.down.b),
                torch.ones_like(result),
            )

        out[backend] = {
            name: measure(fn, args.repeats)
            for name, fn in (
                ("adapter_forward", adapter),
                ("adapter_forward_backward", adapter_grad),
                ("expert_forward_backward", expert_grad),
            )
        }
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("model", "data", "out"):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--layer", type=int, default=11)
    p.add_argument("--repeats", type=int, default=5)
    args = p.parse_args()
    if args.repeats < 1:
        p.error("--repeats must be positive")
    args.out.write_text(json.dumps(benchmark(args), indent=2) + "\n")

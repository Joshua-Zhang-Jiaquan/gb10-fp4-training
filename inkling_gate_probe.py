"""Measure real message-gate activations, saved storage and the two input gradients."""

import argparse
import json
from pathlib import Path
from statistics import median

import numpy as np
import torch
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopMessageGate,
)

from inkling_message import wrapped
from inkling_model import add_adapters, load_packed


def capture(model_path, data):
    model, _ = load_packed(model_path)
    torch.manual_seed(20261129)
    add_adapters(model)
    model.train()
    values = {}

    class Captured(Exception):
        pass

    def hook(module, args):
        values.update(
            inputs=[x.detach().cpu() for x in args],
            strides=[tuple(x.stride()) for x in args],
            eps=module.norm.eps,
            weights=[
                w.weight.detach().cpu()
                for w in (
                    module.down_proj,
                    module.forget_gate_proj,
                    module.message_gate_proj,
                )
            ],
        )
        raise Captured

    handles = [
        m.register_forward_pre_hook(hook)
        for m in model.modules()
        if isinstance(m, Inkling2LoopMessageGate)
    ]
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
        for handle in handles:
            handle.remove()
    if not values:
        raise RuntimeError("message gate was not reached")
    return values


def storage_hook(objects, saves):
    def pack(x):
        storage = x.untyped_storage()
        identity = objects.setdefault(storage.data_ptr(), len(objects))
        saves.append(
            {
                "shape": list(x.shape),
                "stride": list(x.stride()),
                "dtype": str(x.dtype),
                "storage": identity,
                "storage_bytes": storage.nbytes(),
                "logical_bytes": x.numel() * x.element_size(),
            }
        )
        return x.detach()

    return pack


def measure(values, repeats):
    from types import SimpleNamespace

    inputs = []
    for t, stride in zip(values["inputs"], values["strides"], strict=True):
        view = torch.empty_strided(t.shape, stride, dtype=t.dtype, device="cuda")
        inputs.append(view.copy_(t).requires_grad_())
    h, m = inputs
    down, wf, wg = values["weights"]
    module = Inkling2LoopMessageGate(
        SimpleNamespace(
            hidden_size=h.size(-1),
            loop_gate_rank=down.size(0),
            rms_norm_eps=values["eps"],
        )
    ).cuda()
    for target, weight in zip(
        (module.down_proj, module.forget_gate_proj, module.message_gate_proj),
        (down, wf, wg),
        strict=True,
    ):
        target.weight = torch.nn.Parameter(weight.cuda(), requires_grad=False)
    torch.manual_seed(617)
    dy = torch.randn_like(h)
    modes = (
        "native-joined",
        "gate-edges",
        "branch-remat",
        "gate-remat",
        "whole-gate",
        "whole-remat",
        "paired-forward",
    )
    fns = {mode: wrapped(module, mode) for mode in modes}

    def compute(mode):
        y = fns[mode](h, m)
        return (y.detach(), *torch.autograd.grad(y, (h, m), dy))

    ref = compute(modes[0])
    rows = {}
    for mode in modes:
        objects = {}
        saves = []

        with torch.autograd.graph.saved_tensors_hooks(
            storage_hook(objects, saves), lambda x: x
        ):
            actual = compute(mode)
        comparison = {}
        for label, a, b in zip(
            ("output", "hidden_gradient", "message_gradient"), actual, ref, strict=True
        ):
            comparison[label] = {
                "different": (a != b).sum().item(),
                "max_abs": (a - b).abs().max().item(),
            }
        unique = {x["storage"]: x["storage_bytes"] for x in saves}
        rows[mode] = {
            "comparison": comparison,
            "saved": saves,
            "unique_saved_bytes": sum(unique.values()),
            "logical_saved_bytes": sum(x["logical_bytes"] for x in saves),
            "samples_ms": [],
        }

    # Two uses of the same inputs expose rounding changes when autograd adds
    # contributions from more than one gate, as happens on shared loop states.
    def shared(mode):
        one = fns[mode](h, m)
        two = fns[mode](h, m)
        return torch.autograd.grad((one, two), (h, m), (dy, dy.flip(0)))

    shared_ref = shared(modes[0])
    for mode in modes:
        rows[mode]["shared_input_gradients"] = {
            name: {
                "different": (a != b).sum().item(),
                "max_abs": (a - b).abs().max().item(),
            }
            for name, a, b in zip(
                ("hidden", "message"), shared(mode), shared_ref, strict=True
            )
        }
    del ref, actual
    for i in range(repeats):
        for mode in modes if i % 2 == 0 else reversed(modes):
            begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            begin.record()
            compute(mode)
            end.record()
            end.synchronize()
            rows[mode]["samples_ms"].append(begin.elapsed_time(end))
    for v in rows.values():
        v["median_ms"] = median(v["samples_ms"])
    return {
        "strides": [list(x.stride()) for x in inputs],
        "target_shape": list(h.shape),
        "rank": down.size(0),
        "results": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=15)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    torch.use_deterministic_algorithms(True)
    report = measure(capture(args.model, args.data), args.repeats)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")

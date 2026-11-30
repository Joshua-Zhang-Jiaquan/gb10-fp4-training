"""Attribute selected materializing ATen operations in one warmed full update."""

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from inkling_model import add_adapters, load_packed
from inkling_short_conv import enable_short_conv_dx
from inkling_train import checkpoint_training_regions, chunked_training_loss, one_update


class Operators(TorchDispatchMode):
    included = frozenset(
        {
            "aten::bmm",
            "aten::mm",
            "aten::_to_copy",
            "aten::copy_",
            "aten::clone",
            "aten::mul",
            "aten::add",
            "aten::sub",
            "aten::cat",
            "aten::pow",
            "aten::index_select",
            "aten::index_add_",
            "aten::sum",
            "aten::constant_pad_nd",
            "aten::_softmax",
            "aten::_softmax_backward_data",
            "aten::convolution",
            "aten::convolution_backward",
            "aten::index",
            "aten::where",
            "aten::fill_",
            "aten::add_",
            "aten::div",
            "aten::tanh",
            "aten::tanh_backward",
            "aten::mean",
            "aten::mul_",
        }
    )

    def __init__(self):
        super().__init__()
        self.records = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        name = func._schema.name
        kwargs = kwargs or {}
        if name not in self.included or not args:
            return func(*args, **kwargs)
        inputs = args[0] if isinstance(args[0], (list, tuple)) else args
        tensors = [t for t in inputs if isinstance(t, torch.Tensor)]
        if not tensors or not tensors[0].is_cuda:
            return func(*args, **kwargs)
        first = tensors[0]
        dims = tuple(first.shape)
        # Keep matrix RHS geometry, including stride-zero broadcast operands.
        matrix = name in ("aten::bmm", "aten::mm")
        rhs = (tuple(tensors[1].shape), tuple(tensors[1].stride())) if matrix else ()
        key = (
            str(func),
            str(first.dtype),
            dims,
            tuple(first.stride()) if matrix else (),
            rhs,
        )
        begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        begin.record()
        value = func(*args, **kwargs)
        end.record()
        outputs = value if isinstance(value, (tuple, list)) else (value,)
        count = sum(
            v.numel() * v.element_size() for v in outputs if isinstance(v, torch.Tensor)
        )
        self.records.append((key, count, begin, end))
        return value

    def summary(self):
        grouped = defaultdict(lambda: [0, 0, 0.0])
        for key, count, begin, end in self.records:
            row = grouped[key]
            row[0] += 1
            row[1] += count
            row[2] += begin.elapsed_time(end)
        return sorted(
            (
                {
                    "operator": k[0],
                    "dtype": k[1],
                    "input_shape": k[2],
                    "input_strides": k[3],
                    "rhs": k[4],
                    "calls": v[0],
                    "logical_output_bytes": v[1],
                    "stream_ms": v[2],
                }
                for k, v in grouped.items()
            ),
            key=lambda r: -r["stream_ms"],
        )


def run(args):
    torch.use_deterministic_algorithms(True)
    cap = float(os.getenv("INKLING_CUDA_BUDGET_GIB", "84"))
    torch.cuda.set_per_process_memory_fraction(
        cap * 2**30 / torch.cuda.get_device_properties(0).total_memory
    )
    model, _ = load_packed(args.model)
    torch.manual_seed(20261129)
    add_adapters(model)
    model.train()
    checkpoint_training_regions(model, args.regions)
    if os.getenv("INKLING_SHORT_CONV_DX") == "1":
        enable_short_conv_dx(model)
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=1e-4, fused=True
    )
    data = np.load(args.data / "train.npy", mmap_mode="r")
    one_update(model, opt, data, 0, 4, 256)
    rows = torch.tensor(data[4:8], device="cuda", dtype=torch.long)
    opt.zero_grad(set_to_none=True)
    with Operators() as fwd:
        loss = chunked_training_loss(
            model, rows[:, :-1].contiguous(), rows[:, 1:].reshape(-1), 256
        )
    with Operators() as bwd:
        (loss * 1.0).backward()
    torch.cuda.synchronize()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(
            {
                "loss": loss.item(),
                "checkpoint_regions": args.regions,
                "tiled_adapter": model.model.layers[0].mlp.experts.tiled_adapter,
                "fused_rms": model.fused_rms,
                "fused_sink": model.fused_sink,
                "torch": str(torch.__version__),
                "cuda": torch.version.cuda,
                "forward": fwd.summary(),
                "backward": bwd.summary(),
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "data", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--regions", default="residuals-4")
    run(p.parse_args())

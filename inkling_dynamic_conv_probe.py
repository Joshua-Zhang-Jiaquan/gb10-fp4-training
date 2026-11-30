"""Measure four-tap dynamic K/V convolution on the first full-attention layer."""

import argparse
import json
import math
from functools import partial
from pathlib import Path
from statistics import median

import numpy as np
import torch
from torch.nn import functional as F
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopDynamicShortConvolution,
)

from inkling_batched_pointer_probe import measure_methods
from inkling_dynamic_conv import fused
from inkling_model import add_adapters, load_packed


def reference(x, static, dynamic):
    batch, length, channels = x.shape
    heads = dynamic.size(2)
    residual = x.float()
    windows = F.pad(residual.transpose(1, 2), (3, 0)).unfold(-1, 4, 1)
    windows = windows.flip(-1).transpose(1, 2).reshape(batch, length, heads, -1, 4)
    weights = static.T.view(heads, -1, 4) + dynamic.unsqueeze(-2)
    value = (windows * weights).sum(-1).reshape(batch, length, channels)
    return ((value + residual) / math.sqrt(9)).to(x.dtype)


def run(args):
    torch.use_deterministic_algorithms(True)
    model, _ = load_packed(args.model)
    torch.manual_seed(20261129)
    add_adapters(model)
    model.train()
    cases = {}

    class Captured(Exception):
        pass

    def capture(name, module, inputs, kwargs, out):
        x = inputs[0] if inputs else kwargs["hidden_states"]
        conditioning = inputs[1] if len(inputs) > 1 else kwargs["dynamic_input"]
        if kwargs.get("conv_mask") is not None or module.conv_kernel_size != 4:
            return
        dynamic = (
            module.weight_proj(conditioning)
            .float()
            .view(*x.shape[:2], module.num_heads, 4)
        )
        cases[name] = (x, module.static_weight.float(), dynamic, out)
        if len(cases) == 2:
            raise Captured

    handles = [
        m.register_forward_hook(partial(capture, name), with_kwargs=True)
        for name, m in model.named_modules()
        if isinstance(m, Inkling2LoopDynamicShortConvolution)
    ]
    data = np.load(args.data / "train.npy", mmap_mode="r")
    ids = torch.tensor(data[:4, :-1], device="cuda", dtype=torch.long)
    try:
        with torch.no_grad():
            model.model(input_ids=ids, use_cache=False)
    except Captured:
        pass
    finally:
        for handle in handles:
            handle.remove()
    if len(cases) != 2:
        raise RuntimeError("expected to capture both dynamic K/V modules")
    result = {}
    for name, (x, static, dynamic, actual) in cases.items():
        expected = reference(x, static, dynamic)
        torch.testing.assert_close(expected, actual, rtol=0, atol=0)
        methods = {"reference": partial(reference, x, static, dynamic)}
        for order in (0, 1, 2):
            for block in (64, 128, 256):
                methods[f"{order}-{block}"] = partial(
                    fused, x, static, dynamic, order, block
                )
        rows = {}
        for key, fn in methods.items():
            out = fn()
            rows[key] = {
                "different": int((out != expected).sum()),
                "max_abs": (out.float() - expected.float()).abs().max().item(),
                "output_stride": list(out.stride()),
            }
        for key, trials in measure_methods(methods).items():
            rows[key].update(median_ms=median(trials), samples_ms=trials)
        result[name] = {"shape": list(x.shape), "dtype": str(x.dtype), "results": rows}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "data", "out"):
        parser.add_argument("--" + key, required=True, type=Path)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(run(args), indent=2, allow_nan=False) + "\n")

"""Measure four-tap dynamic K/V convolution on the first full-attention layer."""

import argparse
import json
import math
from functools import partial
from pathlib import Path
from statistics import median

import numpy as np
import torch
import triton
import triton.language as tl
from torch.nn import functional as F
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopDynamicShortConvolution,
)

from inkling_batched_pointer_probe import measure_methods
from inkling_model import add_adapters, load_packed


@triton.jit
def _dynamic_taps(
    x,
    static,
    dynamic,
    y,
    length: tl.constexpr,
    channels: tl.constexpr,
    heads: tl.constexpr,
    xs: tl.constexpr,
    ss: tl.constexpr,
    ds: tl.constexpr,
    order: tl.constexpr,
    block: tl.constexpr,
):
    row = tl.program_id(0)
    batch, time = row // length, row % length
    c = tl.program_id(1) * block + tl.arange(0, block)
    head = c // (channels // heads)
    current = x + batch * xs[0] + time * xs[1] + c * xs[2]
    residual = tl.load(current, c < channels, 0).to(tl.float32)
    products = ()
    for k in tl.static_range(4):
        base = tl.load(static + k * ss[0] + c * ss[1], c < channels, 0)
        delta = tl.load(
            dynamic + batch * ds[0] + time * ds[1] + head * ds[2] + k * ds[3],
            c < channels,
            0,
        )
        state = tl.load(current - k * xs[1], (c < channels) & (time >= k), 0).to(
            tl.float32
        )
        products += ((base + delta) * state,)
    if order == 0:
        value = ((products[0] + products[1]) + products[2]) + products[3]
    elif order == 1:
        value = (products[0] + products[1]) + (products[2] + products[3])
    else:
        value = (products[0] + products[2]) + (products[1] + products[3])
    tl.store(y + row * channels + c, (value + residual) * (1.0 / 3.0), c < channels)


def fused(x, static, dynamic, order, block):
    batch, length, channels = x.shape
    out = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    _dynamic_taps[(batch * length, triton.cdiv(channels, block))](
        x,
        static,
        dynamic,
        out,
        length,
        channels,
        dynamic.size(2),
        x.stride(),
        static.stride(),
        dynamic.stride(),
        order,
        block,
        enable_fp_fusion=False,
    )
    return out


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

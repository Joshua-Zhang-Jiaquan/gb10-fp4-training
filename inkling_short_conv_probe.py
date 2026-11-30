"""Compare four-tap training kernels at the actual static convolution call sites."""

import argparse
import hashlib
import json
import math
from collections import Counter
from functools import partial
from pathlib import Path
from statistics import median

import numpy as np
import torch

from inkling_batched_pointer_probe import measure_methods
from inkling_model import add_adapters, load_packed
from inkling_short_conv import (
    FrozenCausalConv,
    Inkling2LoopShortConvolution,
    training_forward,
)


def differences(x, y):
    return {
        "different": int((x != y).sum()),
        "max_abs": (x.float() - y.float()).abs().max().item(),
    }


def probe(args):
    torch.manual_seed(20261129)
    torch.use_deterministic_algorithms(True)
    model, _ = load_packed(args.model)
    add_adapters(model)
    model.train()
    rows = []
    timed = set()

    def inspect(name, module, inputs, kw, out):
        h = inputs[0] if inputs else kw["hidden_states"]
        mask = kw.get("conv_mask", inputs[3] if len(inputs) > 3 else None)
        if not out.requires_grad:
            return
        entry = {
            "name": name,
            "shape": list(h.shape),
            "dtype": str(h.dtype),
            "input_stride": list(h.stride()),
            "reference_output_stride": list(out.stride()),
            "mask": mask is not None,
            "modes": {},
        }
        identity = (tuple(h.shape), tuple(h.stride()), h.dtype, tuple(out.stride()))
        x = h.detach().requires_grad_()
        dy = torch.randn_like(out)

        def calc(mode):
            v = training_forward(module, mode)(x, conv_mask=mask)
            return v.detach(), torch.autograd.grad(v, x, dy)[0]

        ref, grad = calc("dx")
        assert torch.equal(ref, out)
        methods = {mode: partial(calc, mode) for mode in ("dx", *args.modes)}
        for mode, fn in methods.items():
            v, dv = fn()
            entry["modes"][mode] = {
                "output": differences(v, ref),
                "dx": differences(dv, grad),
                "stride": list(v.stride()),
            }
        if identity not in timed:
            timed.add(identity)
            measurements = measure_methods(methods)
            for mode, trials in measurements.items():
                entry["modes"][mode].update(samples_ms=trials, median_ms=median(trials))
        rows.append(entry)

    handles = []
    for name, m in model.named_modules():
        if isinstance(m, Inkling2LoopShortConvolution):
            m.forward = training_forward(m, "dx")
            handles.append(
                m.register_forward_hook(partial(inspect, name), with_kwargs=True)
            )
    ids = torch.tensor(
        np.load(args.data / "train.npy", mmap_mode="r")[:4, :-1],
        device="cuda",
        dtype=torch.long,
    )
    try:
        model.model(input_ids=ids, use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    if not rows:
        raise RuntimeError("no static convolution calls captured")
    return {
        "calls": len(rows),
        "physical_modules": len(Counter(row["name"] for row in rows)),
        "rows": rows,
    }


def layout_witness(args):
    torch.use_deterministic_algorithms(True)
    model, _ = load_packed(args.model)
    torch.manual_seed(20261129)
    add_adapters(model)
    model.train()
    ids = torch.tensor(
        np.load(args.data / "train.npy", mmap_mode="r")[:4, :-1],
        device="cuda",
        dtype=torch.long,
    )
    convs = [m for m in model.modules() if isinstance(m, Inkling2LoopShortConvolution)]
    originals = [m.forward for m in convs]

    def contiguous(fn):
        def call(*a, **kw):
            return fn(*a, **kw).contiguous()

        return call

    observed = []

    def record(name, module, inputs, out):
        v = (
            out
            if isinstance(out, torch.Tensor)
            else out[0]
            if isinstance(out, tuple)
            else None
        )
        if isinstance(v, torch.Tensor):
            raw = v.detach().contiguous().view(torch.uint8).cpu().numpy()
            observed.append(
                {
                    "name": name,
                    "shape": list(v.shape),
                    "stride": list(v.stride()),
                    "value_sha256": hashlib.sha256(memoryview(raw)).hexdigest(),
                }
            )

    handles = [
        m.register_forward_hook(partial(record, name))
        for name, m in model.named_modules()
        if (
            name.startswith("model.layers.0.")
            and type(m).__name__.removeprefix("Parametrized").startswith("Inkling2Loop")
        )
        or (name.startswith("model.layers.") and len(name.split(".")) == 3)
    ]
    modes = ("dx", "control-contiguous", "edges", "layout")
    runs = {}
    try:
        for mode in modes:
            for m, original in zip(convs, originals, strict=True):
                m.forward = original
                m.forward = (
                    contiguous(training_forward(m, "dx"))
                    if mode == "control-contiguous"
                    else training_forward(m, mode)
                )
            observed = []
            logits = model(input_ids=ids, use_cache=False, logits_to_keep=1).logits
            record("sampled_logits", None, None, logits)
            del logits
            runs[mode] = observed
    finally:
        for h in handles:
            h.remove()
    return {"modes": list(modes), "runs": runs}


def gradient_layouts(args):
    from inkling_short_conv import set_short_conv
    from inkling_train import chunked_training_loss

    torch.use_deterministic_algorithms(True)
    model, _ = load_packed(args.model)
    torch.manual_seed(20261129)
    add_adapters(model)
    model.train()
    set_short_conv(model, "layout")
    samples = {}
    counts = Counter()

    def capture(mod, inputs, kwargs, y):
        h = inputs[0] if inputs else kwargs["hidden_states"]
        description = (tuple(h.shape), tuple(h.stride()), h.dtype)

        def incoming(dy):
            key = (*description, tuple(dy.stride()), dy.dtype)
            counts[key] += 1
            if key not in samples:
                samples[key] = (dy.detach(), mod.conv1d.weight.detach())

        y.register_hook(incoming)

    handles = [
        m.register_forward_hook(capture, with_kwargs=True)
        for m in model.modules()
        if isinstance(m, Inkling2LoopShortConvolution)
    ]
    data = np.load(args.data / "train.npy", mmap_mode="r")[:4]
    ids = torch.tensor(data[:, :-1], device="cuda", dtype=torch.long)
    labels = torch.tensor(data[:, 1:], device="cuda", dtype=torch.long).reshape(-1)
    try:
        loss = chunked_training_loss(model, ids, labels, 256)
        loss.backward()
    finally:
        for h in handles:
            h.remove()
    rows = []

    for key, (dy, w) in samples.items():
        shape, stride, dtype, dy_stride, _ = key
        h = (
            torch.empty_strided(shape, stride, device="cuda", dtype=dtype)
            .zero_()
            .requires_grad_()
        )
        residual = h.float()
        control = ((FrozenCausalConv.apply(residual, w) + residual) / math.sqrt(5)).to(
            dtype
        )
        forms = {
            "dx": control,
            "layout": FrozenCausalConv.apply(residual, w, "layout", residual, dtype),
        }
        for mode in ("layout-joined", "tiled"):
            forms[mode] = FrozenCausalConv.apply(h, w, mode, None, dtype)
        methods = {
            n: partial(torch.autograd.grad, v, h, dy, retain_graph=True)
            for n, v in forms.items()
        }
        reference = methods["dx"]()[0]
        metrics = {
            name: differences(fn()[0], reference) for name, fn in methods.items()
        }
        for name, times in measure_methods(methods).items():
            metrics[name].update(samples_ms=times, median_ms=median(times))
        rows.append(
            {
                "shape": shape,
                "input_dtype": str(dtype),
                "input_stride": stride,
                "incoming_stride": dy_stride,
                "calls": counts[key],
                "results": metrics,
            }
        )
    return {"loss": float(loss.detach()), "cases": rows}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("model", "data", "out"):
        p.add_argument("--" + flag, required=True, type=Path)
    p.add_argument(
        "--modes",
        nargs="+",
        default=("forward", "edges", "joined", "layout-forward", "layout"),
    )
    p.add_argument(
        "--layout-witness",
        action="store_true",
        help="compare an output-stride-only control with both fused layouts",
    )
    p.add_argument(
        "--gradient-layouts",
        action="store_true",
        help="capture and time gradients entering every static convolution in the actual training objective",
    )
    args = p.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.gradient_layouts and args.layout_witness:
        p.error("choose one probe")
    run = (
        gradient_layouts
        if args.gradient_layouts
        else layout_witness
        if args.layout_witness
        else probe
    )
    args.out.write_text(json.dumps(run(args), indent=2, allow_nan=False) + "\n")

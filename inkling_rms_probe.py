"""Check local normalization values and input gradients throughout one real update."""

import argparse
import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from inkling_model import add_adapters, load_packed
from inkling_rms import OrderedRMS, launch_ordered
from inkling_short_conv import enable_short_conv_dx
from inkling_train import checkpoint_training_regions, one_update


def reference(x, weight, epsilon):
    value = x.float()
    normalized = value * torch.rsqrt(value.square().mean(-1, keepdim=True) + epsilon)
    if weight is not None:
        normalized = weight * normalized
    return normalized.to(x.dtype)


def compare(args):
    torch.use_deterministic_algorithms(True)
    if budget := os.getenv("INKLING_CUDA_BUDGET_GIB"):
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(float(budget) * 2**30 / total)
    net, _ = load_packed(args.model)
    if net.fused_rms != "ordered":
        raise ValueError("this probe requires INKLING_FUSED_RMS=ordered")
    if os.getenv("INKLING_SHORT_CONV_DX") == "1":
        enable_short_conv_dx(net)
    torch.manual_seed(20261129)
    add_adapters(net)
    net.train()
    checkpoint_training_regions(net, "mixers")
    opt = torch.optim.AdamW(
        [p for p in net.parameters() if p.requires_grad], lr=1e-4, fused=True
    )
    groups = {}
    original = OrderedRMS.forward

    def record(key, actual, expected):
        counts = groups.setdefault(
            key, {"calls": 0, "elements": 0, "differences": 0, "max_abs": 0.0}
        )
        count = int((actual != expected).sum())
        counts["calls"] += 1
        counts["elements"] += actual.numel()
        counts["differences"] += count
        if count:
            counts["max_abs"] = max(
                counts["max_abs"],
                (actual.float() - expected.float()).abs().max().item(),
            )

    def key(x, weight):
        return (
            tuple(x.shape),
            str(x.dtype),
            str(weight.dtype) if weight is not None else None,
        )

    def forward(ctx, x, weight, epsilon):
        value = original(ctx, x, weight, epsilon)
        ctx.epsilon = epsilon
        record("forward " + str(key(x, weight)), value, reference(x, weight, epsilon))
        return value

    def backward(ctx, dy):
        # Checkpoint hooks permit exactly one unpack of these saved tensors.
        x, weight, inverse = ctx.saved_tensors
        value = launch_ordered(x, weight, dy.contiguous(), inverse, 0.0)
        with torch.enable_grad():
            detached = x.detach().requires_grad_()
            expected = torch.autograd.grad(
                reference(detached, weight, ctx.epsilon), detached, dy
            )[0]
        record(
            "backward " + str((*key(x, weight), tuple(dy.stride()))), value, expected
        )
        return value, None, None

    with (
        patch.object(OrderedRMS, "forward", staticmethod(forward)),
        patch.object(OrderedRMS, "backward", staticmethod(backward)),
    ):
        rows = np.load(args.data / "train.npy", mmap_mode="r")
        loss = one_update(net, opt, rows, 0, 4, 256)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps({"loss": float(loss), "groups": groups}, indent=2) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("model", "data", "out"):
        parser.add_argument("--" + field, type=Path, required=True)
    compare(parser.parse_args())

"""Check native row scaling and time it on a complete fixed-loop checkpoint."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median

import numpy as np
import torch

import inkling_weights as weights
from inkling_decode_compare import cached_logits
from inkling_eval import generation_trial
from inkling_model import load_packed


def check_projection(projection):
    master = projection.master
    e, n, half_k = master.codes.shape
    x = torch.randn(e, 17, half_k * 2, device="cuda", dtype=torch.bfloat16)
    x[:, 0] = 0
    x.requires_grad_()
    dy = torch.randn(e, 17, n, device="cuda", dtype=x.dtype)
    samples = []
    for enabled in (False, True):
        weights.USE_FUSED_ROW_SCALE = enabled
        y = weights.TokenProduct.apply(x, master)
        (dx,) = torch.autograd.grad(y, x, dy)
        samples.append((y.detach(), dx))
    matches = [torch.equal(a, b) for a, b in zip(*samples, strict=True)]
    if not all(matches):
        raise RuntimeError(
            f"row scaling changed projection outputs or gradients: {matches}"
        )
    return {
        "experts": e,
        "rows": 17,
        "in_features": half_k * 2,
        "out_features": n,
        "exact_forward": matches[0],
        "exact_input_gradient": matches[1],
    }


def benchmark(args):
    torch.manual_seed(20261129)
    model, _ = load_packed(args.model)
    projection = next(
        p
        for p in model.model.layers[0].modules()
        if isinstance(p, weights.InklingProjection) and p.master.codes.size(0) == 1
    )
    projection_check = check_projection(projection)
    rows = np.load(args.data / "dev.npy")
    prompt = torch.tensor(rows[:1, :-1], device="cuda", dtype=torch.long)
    continuation = torch.tensor(rows[1:2, :8], device="cuda", dtype=torch.long)
    samples, trials = [], []
    routes = []

    def capture_route(index):
        def hook(module, inputs):
            counts = torch.bincount(
                inputs[1].flatten(), minlength=module.count
            ).tolist()
            master = module.up.master
            routes.append(
                {
                    "layer": index,
                    "counts": counts,
                    "n": master.codes.size(1),
                    "k": master.codes.size(2) * 2,
                    "padding_ratio": len(counts) * max(counts) / sum(counts),
                }
            )

        return hook

    hooks = [
        layer.mlp.experts.register_forward_pre_hook(capture_route(i))
        for i, layer in enumerate(model.model.layers)
    ]
    with torch.inference_mode():
        model(prompt, use_cache=False, logits_to_keep=1)
    for hook in hooks:
        hook.remove()
    routes.sort(key=lambda r: r["padding_ratio"])
    for enabled in (False, True):
        weights.USE_FUSED_ROW_SCALE = enabled
        samples.append(cached_logits(model, prompt, continuation))
        generation_trial(model, prompt, 2)
    if not torch.equal(*samples):
        raise RuntimeError("row scaling changed cached full-model logits")
    for repeat in range(args.repeats):
        for enabled in (False, True) if repeat % 2 == 0 else (True, False):
            weights.USE_FUSED_ROW_SCALE = enabled
            torch.cuda.reset_peak_memory_stats()
            row = generation_trial(model, prompt, args.new_tokens)
            row.update(
                fused=enabled,
                repeat=repeat + 1,
                peak_bytes=torch.cuda.max_memory_allocated(),
            )
            trials.append(row)
            print(json.dumps(row), flush=True)
    return {
        "device": torch.cuda.get_device_name(),
        "torch_version": str(torch.__version__),
        "projection": projection_check,
        "identical_cached_logits": samples[0].numel(),
        "median_prefill_route": routes[len(routes) // 2],
        "sample_logits_sha256": hashlib.sha256(
            samples[0].numpy().tobytes()
        ).hexdigest(),
        "trials": trials,
        "medians": {
            label: {
                key: median(r[key] for r in trials if r["fused"] == flag)
                for key in (
                    "ttft_s",
                    "prefill_tokens_s",
                    "decode_tokens_s",
                    "end_to_end_s",
                    "peak_bytes",
                )
            }
            for label, flag in (("pytorch", False), ("fused", True))
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "data", "out"):
        p.add_argument("--" + key, required=True, type=Path)
    p.add_argument("--repeats", type=int, default=4)
    p.add_argument("--new-tokens", type=int, default=32)
    args = p.parse_args()
    if args.repeats < 2 or args.new_tokens < 2:
        p.error("at least two repeats and two output tokens required")
    result = benchmark(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")

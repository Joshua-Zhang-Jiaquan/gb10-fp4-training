"""Time the released sliding attention and SDPA on identical captured tensors."""

import argparse
import json
import warnings
from pathlib import Path
from statistics import median
from unittest.mock import patch

import numpy as np
import torch
from torch.nn.attention import SDPBackend
from transformers.models.inkling2_loop import modeling_inkling2_loop as inkling

from inkling_eval import load_live_adapters
from inkling_model import load_packed
from inkling_sink import SinkSoftmax, sdpa_with_sink, set_sink_attention


def grouped_head_product(left, shared, transposed):
    batch, heads, queries, width = left.shape
    kv_heads = shared.size(1)
    a = left.reshape(batch * kv_heads, heads // kv_heads * queries, width)
    b = shared.flatten(0, 1)
    out = torch.bmm(a, b.mT if transposed else b)
    return out.reshape(batch, heads, queries, out.size(-1))


class PerHeadGradient(torch.autograd.Function):
    """Share K/V reads while retaining the per-query-head BF16 weight gradients."""

    @staticmethod
    def forward(ctx, left, shared, transposed):
        ctx.save_for_backward(left, shared)
        ctx.transposed = transposed
        return grouped_head_product(left, shared, transposed)

    @staticmethod
    def backward(ctx, dy):
        left, shared = ctx.saved_tensors
        dl = grouped_head_product(dy, shared, not ctx.transposed)
        per_head = (
            torch.matmul(dy.mT, left) if ctx.transposed else torch.matmul(left.mT, dy)
        )
        ds = per_head.reshape(
            shared.shape[0], shared.shape[1], -1, *shared.shape[-2:]
        ).sum(2)
        return dl, ds, None


def capture(args):
    model, _ = load_packed(args.model)
    load_live_adapters(model, args.model, args.adapters)
    set_sink_attention(model, False)
    target = model.model.layers[args.layer].self_attn
    if not isinstance(target, inkling.Inkling2LoopSlidingAttention):
        raise TypeError("select a sliding attention layer")
    original = inkling.eager_attention_forward
    captured = {}

    class Captured(Exception):
        pass

    def hook(module, query, key, value, attention_mask, **kwargs):
        if module is not target:
            return original(module, query, key, value, attention_mask, **kwargs)
        captured.update(
            query=query,
            key=key,
            value=value,
            bias=kwargs["position_bias"],
            sink=kwargs["sinks"],
        )
        captured["mask"] = attention_mask
        raise Captured

    rows = np.load(args.data / "train.npy", mmap_mode="r")
    ids = torch.tensor(rows[:4, :-1], dtype=torch.long, device="cuda")
    with patch.object(inkling, "eager_attention_forward", hook), torch.no_grad():
        try:
            model.model(input_ids=ids, use_cache=False)
        except Captured:
            pass
    if not captured:
        raise RuntimeError("attention callback did not execute")
    mask = captured.pop("mask")
    return target, mask, {k: v.detach().requires_grad_() for k, v in captured.items()}


def run(args):
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(537)
    module, mask, inputs = capture(args)
    q, k, v, bias, sink = inputs.values()
    if module.attention_dropout:
        raise ValueError("expected zero training attention dropout")
    dy = torch.randn_like(q.transpose(1, 2).contiguous())

    def compute(backend):
        if backend == "eager":
            y, _ = inkling.eager_attention_forward(
                module,
                q,
                k,
                v,
                mask,
                scaling=module.scaling,
                position_bias=bias,
                sinks=sink,
            )
        elif backend in ("ordered", "shared-kv", "per-head-gradient"):

            def product(left, shared, transposed):
                if backend == "ordered":
                    expanded = inkling.repeat_kv(shared, module.num_key_value_groups)
                    return torch.matmul(left, expanded.mT if transposed else expanded)
                if backend == "shared-kv":
                    return grouped_head_product(left, shared, transposed)
                return PerHeadGradient.apply(left, shared, transposed)

            scores = product(q, k, True)
            prob = SinkSoftmax.apply(scores, bias, mask, sink, module.scaling, True)
            y = product(prob, v, False).transpose(1, 2).contiguous()
        else:
            y = sdpa_with_sink(
                module,
                q,
                k,
                v,
                mask,
                bias,
                sink,
                module.scaling,
                getattr(SDPBackend, backend),
            )
        return (y.detach(), *torch.autograd.grad(y, tuple(inputs.values()), dy))

    comparison = "ordered" if args.kv_layout else "eager"
    reference = compute(comparison)
    torch.cuda.synchronize()
    results = {}
    backends = (
        ("ordered", "shared-kv", "per-head-gradient")
        if args.kv_layout
        else (
            "eager",
            "MATH",
            "EFFICIENT_ATTENTION",
            "FLASH_ATTENTION",
            "CUDNN_ATTENTION",
        )
    )
    for backend in backends:
        with warnings.catch_warnings(record=True) as caught:
            try:
                actual = compute(backend)
                torch.cuda.synchronize()
            except (RuntimeError, NotImplementedError) as exc:
                results[backend] = {
                    "unsupported": str(exc),
                    "diagnostics": [str(w.message) for w in caught],
                }
                continue
        stats = {}
        for name, a, b in zip(
            ("output", *inputs.keys()), actual, reference, strict=True
        ):
            diff = a.float() - b.float()
            stats[name] = {
                "exact": torch.equal(a, b),
                "max_abs": diff.abs().max().item(),
                "relative_l2": (diff.norm() / b.float().norm().clamp_min(1e-30)).item(),
            }
        results[backend] = {"comparison": stats, "forward_backward_ms": []}
    available = [name for name, row in results.items() if "comparison" in row]
    for i in range(args.repeats):
        for backend in available if i % 2 == 0 else reversed(available):
            start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            compute(backend)
            stop.record()
            stop.synchronize()
            results[backend]["forward_backward_ms"].append(start.elapsed_time(stop))
    for backend in available:
        row = results[backend]
        row["median_ms"] = median(row["forward_backward_ms"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(
            {
                "layer": args.layer,
                "comparison": comparison,
                "inputs": {
                    k: {"shape": list(t.shape), "dtype": str(t.dtype)}
                    for k, t in inputs.items()
                },
                "results": results,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "data", "adapters", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument(
        "--kv-layout",
        action="store_true",
        help="benchmark shared key/value contractions and both gradient accumulation orders",
    )
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    run(args)

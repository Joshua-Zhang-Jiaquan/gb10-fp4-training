"""Measure causal BF16 tiled products on the released Inkling sliding attention shapes."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch
import triton
import triton.language as tl

from inkling_attention_probe import capture
from inkling_sink import CompactSinkSoftmax, PerHeadGradient, grouped_head_product


@triton.jit
def _product(
    A,
    B,
    Out,
    H: tl.constexpr,
    GROUP: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    AB: tl.constexpr,
    AH: tl.constexpr,
    AM: tl.constexpr,
    AK: tl.constexpr,
    BB: tl.constexpr,
    BH: tl.constexpr,
    BK: tl.constexpr,
    BN: tl.constexpr,
    MODE: tl.constexpr,
    TM: tl.constexpr,
    TN: tl.constexpr,
    TK: tl.constexpr,
):
    rm, cn, bh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    m = rm * TM + tl.arange(0, TM)
    n = cn * TN + tl.arange(0, TN)
    a = A + (bh // H) * AB + (bh % H) * AH
    b = B + (bh // H) * BB + ((bh % H) // GROUP) * BH
    acc = tl.full((TM, TN), 0, tl.float32)
    if MODE != "scores" or cn * TN < (rm + 1) * TM:
        start = 0
        end = K // TK
        if MODE == "context":
            end = tl.minimum(end, tl.cdiv((rm + 1) * TM, TK))
        if MODE == "transpose":
            start = rm * TM // TK
        for tile in range(start, end):
            k = tile * TK + tl.arange(0, TK)
            x = tl.load(a + m[:, None] * AM + k[None, :] * AK)
            w = tl.load(b + k[:, None] * BK + n[None, :] * BN)
            acc = tl.dot(x, w, acc)
    tl.store(Out + (bh * M + m[:, None]) * N + n[None, :], acc.to(tl.bfloat16))


def product(left, right, mode, tile):
    batch, heads, m, k = left.shape
    n = right.size(-1)
    tm, tn, tk = tile
    if (
        left.dtype != torch.bfloat16
        or right.dtype != left.dtype
        or not left.is_cuda
        or right.device != left.device
        or right.size(0) != batch
        or heads % right.size(1)
        or right.size(-2) != k
        or m % tm
        or n % tn
        or k % tk
    ):
        raise ValueError("unsupported attention tile operands")
    out = left.new_empty(batch, heads, m, n)
    with torch.cuda.device(left.device):
        _product[(m // tm, n // tn, batch * heads)](
            left,
            right,
            out,
            heads,
            heads // right.size(1),
            m,
            n,
            k,
            *left.stride(),
            *right.stride(),
            mode,
            tm,
            tn,
            tk,
            num_warps=4,
        )
    return out


class TileProduct(torch.autograd.Function):
    @staticmethod
    def forward(ctx, left, shared, scores, sparse, tile):
        ctx.save_for_backward(left, shared)
        ctx.scores, ctx.sparse, ctx.tile = scores, sparse, tile
        right = shared.mT if scores else shared
        mode = ("scores" if scores else "context") if sparse else "dense"
        return product(left, right, mode, tile)

    @staticmethod
    def backward(ctx, dy):
        left, shared = ctx.saved_tensors
        mode = ("context" if ctx.scores else "scores") if ctx.sparse else "dense"
        right = shared if ctx.scores else shared.mT
        dl = product(dy, right, mode, ctx.tile)
        a, b = (dy.mT, left) if ctx.scores else (left.mT, dy)
        per_head = product(a, b, "transpose" if ctx.sparse else "dense", ctx.tile)
        ds = per_head.reshape(
            shared.shape[0], shared.shape[1], -1, *shared.shape[-2:]
        ).sum(2)
        return dl, ds, None, None, None


def block_product(left, right, mode, block):
    """Slice the causal GEMMs while preserving cuBLAS for every contraction."""
    width = right.size(-1)
    result = left.new_empty((*left.shape[:-1], width))
    for first in range(0, left.size(-2), block):
        end = min(left.size(-2), first + block)
        a, b = left[..., first:end, :], right
        if mode == "scores":
            b = b[..., :end]
        elif mode == "context":
            a, b = a[..., :end], b[..., :end, :]
        elif mode == "transpose":
            a, b = a[..., first:], b[..., first:, :]
        else:
            raise ValueError(mode)
        if a.size(1) == b.size(1):
            value = torch.matmul(a, b)
        else:
            value = grouped_head_product(a, b, False)
        row = result[..., first:end, :]
        row[..., : value.size(-1)].copy_(value)
        if value.size(-1) < width:
            row[..., value.size(-1) :].zero_()
    return result


class BlockProduct(torch.autograd.Function):
    @staticmethod
    def forward(ctx, left, shared, scores, block):
        ctx.save_for_backward(left, shared)
        ctx.scores, ctx.block = scores, block
        right = shared.mT if scores else shared
        return block_product(left, right, "scores" if scores else "context", block)

    @staticmethod
    def backward(ctx, dy):
        left, shared = ctx.saved_tensors
        dl = block_product(
            dy,
            shared if ctx.scores else shared.mT,
            "context" if ctx.scores else "scores",
            ctx.block,
        )
        a, b = (dy.mT, left) if ctx.scores else (left.mT, dy)
        per_head = block_product(a, b, "transpose", ctx.block)
        ds = per_head.reshape(
            shared.shape[0], shared.shape[1], -1, *shared.shape[-2:]
        ).sum(2)
        return dl, ds, None, None


def measure_relative_sink(args, q, k, bias, mask, sink, scale):
    from inkling_relative import RelativeBias, reverse_rows

    with torch.no_grad():
        scores = PerHeadGradient.apply(q, k, True).detach().requires_grad_()
        positions = torch.arange(q.size(-2), device=q.device)
        distance = positions[:, None] - positions[None, :]
        raw = reverse_rows(bias, distance, 512, True).detach().requires_grad_()
        if not torch.equal(reverse_rows(raw, distance, 512), bias):
            raise ValueError(
                "captured bias differs from the consecutive-position reconstruction"
            )
    dy = torch.randn_like(scores)

    def evaluate(deferred):
        if deferred:
            y = CompactSinkSoftmax.apply(scores, raw, mask, sink, scale, distance)
        else:
            y = CompactSinkSoftmax.apply(
                scores, RelativeBias.apply(raw, distance, True), mask, sink, scale
            )
        return (y.detach(), *torch.autograd.grad(y, (scores, raw, sink), dy))

    ref = evaluate(False)
    actual = evaluate(True)
    matches = {
        name: torch.equal(a, b)
        for name, a, b in zip(
            ("output", "scores", "relative_logits", "sink"), actual, ref, strict=True
        )
    }
    if not all(matches.values()):
        raise RuntimeError(f"relative sink mismatch: {matches}")
    del actual, ref
    cases = {name: {"ms": []} for name in ("materialized", "fused")}
    for idx in range(args.repeats):
        for name in cases if idx % 2 == 0 else reversed(cases):
            start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            evaluate(name == "fused")
            stop.record()
            stop.synchronize()
            cases[name]["ms"].append(start.elapsed_time(stop))
    for name, case in cases.items():
        case["median_ms"] = median(case["ms"])
        torch.cuda.synchronize()
        start_bytes = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        evaluate(name == "fused")
        torch.cuda.synchronize()
        case["additional_peak_bytes"] = torch.cuda.max_memory_allocated() - start_bytes
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(
            {
                "layer": args.layer,
                "shape": list(scores.shape),
                "raw_strides": list(raw.stride()),
                "matches": matches,
                "results": cases,
            },
            indent=2,
        )
        + "\n"
    )


def run(args):
    torch.use_deterministic_algorithms(True)
    if args.capture:
        saved = torch.load(args.capture, weights_only=True)
        inputs = {k: t.cuda().requires_grad_() for k, t in saved["inputs"].items()}
        mask, scale = saved["mask"].cuda(), saved["scale"]
    else:
        module, mask, inputs = capture(args)
        scale = module.scaling
        if module.attention_dropout:
            raise ValueError("test requires zero attention dropout")
    q, k, v, bias, sink = (
        inputs[name] for name in ("query", "key", "value", "bias", "sink")
    )
    if (
        q.shape != (4, 24, 512, 128)
        or k.shape != (4, 8, 512, 128)
        or v.shape != k.shape
        or mask is None
    ):
        raise ValueError(
            "expected the four-sequence sliding attention training workload"
        )
    row, col = torch.triu_indices(512, 512, offset=1, device=q.device)
    if not (mask[..., row, col] < -1e30).all() or not all(
        torch.isfinite(x).all() for x in inputs.values()
    ):
        raise ValueError("probe requires finite inputs with every future key masked")
    torch.manual_seed(537)
    if args.relative_sink:
        return measure_relative_sink(args, q, k, bias, mask, sink, scale)
    dy = torch.randn_like(q.transpose(1, 2).contiguous())
    tile = tuple(args.tile)

    def execute(mode):
        if mode.startswith("cublas-"):
            block = int(mode.split("-")[1])
            scores = BlockProduct.apply(q, k, True, block)
            prob = CompactSinkSoftmax.apply(scores, bias, mask, sink, scale)
            y = BlockProduct.apply(prob, v, False, block).transpose(1, 2).contiguous()
            return (y.detach(), *torch.autograd.grad(y, (q, k, v, bias, sink), dy))
        use_scores = mode in ("dense-tiles", "score-tiles", "both-tiles")
        use_context = mode in ("dense-tiles", "context-tiles", "both-tiles")
        scores = (
            TileProduct.apply(q, k, True, mode != "dense-tiles", tile)
            if use_scores
            else PerHeadGradient.apply(q, k, True)
        )
        prob = CompactSinkSoftmax.apply(scores, bias, mask, sink, scale)
        y = (
            (
                TileProduct.apply(prob, v, False, mode != "dense-tiles", tile)
                if use_context
                else PerHeadGradient.apply(prob, v, False)
            )
            .transpose(1, 2)
            .contiguous()
        )
        return (y.detach(), *torch.autograd.grad(y, (q, k, v, bias, sink), dy))

    reference = execute("selected")
    names = ("selected", "dense-tiles", "score-tiles", "context-tiles", "both-tiles")
    if args.cublas_blocks:
        names = ("selected", "cublas-128", "cublas-256", "cublas-512")
    results = {}
    for mode in names:
        outputs = execute(mode)
        comparisons = {}
        for name, expected, actual in zip(
            ("output", "query", "key", "value", "bias", "sink"),
            reference,
            outputs,
            strict=True,
        ):
            delta = actual.float() - expected.float()
            comparisons[name] = {
                "different": (actual != expected).sum().item(),
                "max_abs": delta.abs().max().item(),
                "relative_l2": (
                    delta.norm() / expected.float().norm().clamp_min(1e-30)
                ).item(),
            }
        results[mode] = {"comparisons": comparisons, "ms": []}
    for i in range(args.repeats):
        for mode in names if i % 2 == 0 else reversed(names):
            start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            execute(mode)
            stop.record()
            stop.synchronize()
            results[mode]["ms"].append(start.elapsed_time(stop))
    for v in results.values():
        v["median_ms"] = median(v["ms"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(
            {
                "layer": args.layer,
                "seed": 537,
                "tile": tile,
                "scale": scale,
                "shapes": {k: list(v.shape) for k, v in inputs.items()},
                "results": results,
            },
            indent=2,
        )
        + "\n"
    )
    print({k: round(v["median_ms"], 3) for k, v in results.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "data", "adapters", "capture"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument(
        "--tile", type=int, nargs=3, choices=(16, 32, 64, 128), default=(32, 64, 32)
    )
    parser.add_argument("--repeats", type=int, default=9)
    method = parser.add_mutually_exclusive_group()
    method.add_argument("--cublas-blocks", action="store_true")
    method.add_argument("--relative-sink", action="store_true")
    args = parser.parse_args()
    if args.repeats < 1 or (
        not args.capture and not all((args.model, args.data, args.adapters))
    ):
        parser.error(
            "supply a local capture or the model, adapters and data; repeats must be positive"
        )
    run(args)

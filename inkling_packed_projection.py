"""Rank-16 expert projections directly from packed NVFP4 adapter factors."""

from contextlib import nullcontext

import torch
import triton
import triton.language as tl

from inkling_packed_adapter import unpack_element


@triton.jit
def _contract(
    x,
    q,
    s,
    g,
    owners,
    source,
    out,
    width: tl.constexpr,
    tile: tl.constexpr,
    transposed: tl.constexpr,
    bm: tl.constexpr,
    bk: tl.constexpr,
):
    row = tl.program_id(0) * bm + tl.arange(0, bm)
    owner = tl.load(owners + tl.program_id(0) * bm // tile)
    valid = tl.load(source + row)
    rank = tl.arange(0, 16)
    acc = tl.full((bm, 16), 0, tl.float32)
    for chunk in range(tl.cdiv(width, bk)):
        k = chunk * bk + tl.arange(0, bk)
        lhs = tl.load(
            x + tl.maximum(valid, 0)[:, None] * width + k[None, :],
            (valid[:, None] >= 0) & (k[None, :] < width),
            0,
        )
        if transposed:
            wi = k[:, None] * 16 + rank[None, :]
        else:
            wi = rank[None, :] * width + k[:, None]
        rhs = unpack_element(
            q, s, g, owner * 16 * width + wi, owner, k[:, None] < width
        )
        acc = tl.dot(lhs, rhs, acc)
    tl.store(out + row[:, None] * 16 + rank[None, :], acc.to(tl.bfloat16))


def contract(x, factor, owners, source, tile, transposed):
    out = x.new_empty((owners.numel(), tile, 16))
    _contract[(source.numel() // 32,)](
        x, *factor.values(), owners, source, out, x.size(1), tile, transposed, 32, 64
    )
    return out


class PackedProjection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, a, b, layer, layout, packed):
        from inkling_grouped import product
        from inkling_tile_epilogue import expand_active
        from native import current_trace

        owners, _, tile, source, bounds, ends = layout
        middle = contract(x, layer.packed_a, owners, source, tile, False)
        base = product(x, ends, layer.master, False, packed)
        packed_b = getattr(b, "_packed_proxy", False)
        ctx.packed_dx = getattr(a, "_packed_proxy", False)
        out = expand_active(
            middle,
            b,
            owners,
            source,
            x.size(0),
            base,
            layer.factor,
            serial=True,
            reuse_base=True,
            packed=layer.packed_b if packed_b else None,
            packed_transposed=False if packed_b else None,
        )
        ctx.layer = layer
        ctx.trace = current_trace()
        ctx.save_for_backward(x, a, middle, owners, source, bounds, ends)
        ctx.tile = tile
        return out

    @staticmethod
    def backward(ctx, dy):
        from inkling_grouped import product
        from inkling_pointer import ordered_gradient
        from inkling_tile_epilogue import expand_active
        from native import trace_launches

        x, a, middle, owners, source, bounds, ends = ctx.saved_tensors
        layer = ctx.layer
        dy = dy.contiguous()
        scaled = (dy * layer.factor).contiguous()
        db = ordered_gradient(scaled, middle, ends, bounds, False)
        narrow = contract(scaled, layer.packed_b, owners, source, ctx.tile, True)
        da = ordered_gradient(x, narrow, ends, bounds, True)
        with trace_launches(ctx.trace) if ctx.trace is not None else nullcontext():
            base = product(dy, ends, layer.master, True)
        dx = expand_active(
            narrow,
            a.mT,
            owners,
            source,
            x.size(0),
            base,
            serial=True,
            reuse_base=True,
            packed=layer.packed_a if ctx.packed_dx else None,
            packed_transposed=True if ctx.packed_dx else None,
        )
        return dx, da, db, None, None, None

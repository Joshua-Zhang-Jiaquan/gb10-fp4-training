"""Assemble active LoRA rows into cuBLAS tiles and combine rounded BF16 products."""

import os
from contextlib import contextmanager, nullcontext
from functools import lru_cache

import torch
import triton
import triton.language as tl

from inkling_packed_adapter import unpack_element


@triton.jit
def _pad(X, Source, Y, H: tl.constexpr, Factor: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    src = tl.load(Source + row)
    col = tl.program_id(1) * B + tl.arange(0, B)
    v = tl.load(X + tl.maximum(src, 0) * H + col, (src >= 0) & (col < H), other=0)
    if Factor != 1:
        v = (v.to(tl.float32) * Factor).to(tl.bfloat16)
    tl.store(Y + row * H + col, v, col < H)


@triton.jit
def _finish(
    Base,
    Delta,
    Slots,
    Out,
    H: tl.constexpr,
    RowStride: tl.constexpr,
    Factor: tl.constexpr,
    B: tl.constexpr,
):
    row = tl.program_id(0)
    slot = tl.load(Slots + row)
    col = tl.program_id(1) * B + tl.arange(0, B)
    base = tl.load(Base + row * RowStride + col, col < H, other=0).to(tl.float32)
    delta = tl.load(Delta + slot * H + col, col < H, other=0).to(tl.float32)
    scaled = (delta * Factor).to(tl.bfloat16).to(tl.float32)
    tl.store(Out + row * H + col, base + scaled, col < H)


def tile_sources(owners, slots, tile):
    source = torch.full(
        (owners.numel() * tile,), -1, device=slots.device, dtype=torch.int32
    )
    source.scatter_(
        0, slots, torch.arange(slots.numel(), device=slots.device, dtype=torch.int32)
    )
    return source


def pad_active_rows(x, source, tile, factor=1.0):
    x = x.contiguous()
    h = x.size(1)
    y = x.new_empty((source.numel() // tile, tile, h))
    with torch.cuda.device(x.device):
        _pad[(source.numel(), triton.cdiv(h, 512))](x, source, y, h, factor, 512)
    return y


@triton.jit
def _expand_rank16(
    Middle,
    Weight,
    Owners,
    Source,
    Base,
    Out,
    Width: tl.constexpr,
    Tile: tl.constexpr,
    WN: tl.constexpr,
    WK: tl.constexpr,
    BaseStride: tl.constexpr,
    Factor: tl.constexpr,
    Add: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    Transpose: tl.constexpr,
    Serial: tl.constexpr,
    Compact: tl.constexpr,
    Scales,
    Gains,
    Packed: tl.constexpr,
):
    first = tl.program_id(0) * BM
    if tl.load(Source + first) >= 0:
        rows = first + tl.arange(0, BM)
        active = tl.load(Source + rows)
        owner = tl.load(Owners + first // Tile)
        middle_row = tl.maximum(active, 0) if Compact else rows
        rank = tl.arange(0, 16)
        cols = tl.program_id(1) * BN + tl.arange(0, BN)
        if Serial:
            product = tl.full((BM, BN), 0, tl.float32)
            for j in tl.static_range(16):
                left = tl.load(Middle + middle_row * 16 + j).to(tl.float32)
                idx = owner * Width * 16 + j * WK + cols * WN
                if Packed:
                    right = unpack_element(
                        Weight, Scales, Gains, idx, owner, cols < Width
                    ).to(tl.float32)
                else:
                    right = tl.load(Weight + idx, cols < Width, 0).to(tl.float32)
                product = tl.fma(left[:, None], right[None, :], product)
        else:
            lhs = tl.load(Middle + middle_row[:, None] * 16 + rank[None, :])
            rhs = tl.load(
                Weight + owner * Width * 16 + rank[:, None] * WK + cols[None, :] * WN,
                cols[None, :] < Width,
                0,
            )
            if Transpose:
                product = tl.trans(tl.dot(tl.trans(rhs), tl.trans(lhs)))
            else:
                product = tl.dot(lhs, rhs)
        value = product.to(tl.bfloat16)
        where = (active[:, None] >= 0) & (cols[None, :] < Width)
        pos = tl.maximum(active, 0)[:, None]
        if Add:
            base = tl.load(Base + pos * BaseStride + cols[None, :], where, 0)
            scaled = (value.to(tl.float32) * Factor).to(tl.bfloat16)
            value = base.to(tl.float32) + scaled.to(tl.float32)
        tl.store(Out + pos * Width + cols[None, :], value, where)


def expand_active(
    middle,
    weight,
    owners,
    source,
    rows,
    base=None,
    factor=1.0,
    *,
    bm=None,
    bn=None,
    transpose=False,
    serial=False,
    reuse_base=False,
    packed=None,
    packed_transposed=None,
):
    # Weight is [expert, output, rank], including a transpose view for dx.
    width, rank = weight.shape[1:]
    wn, wk = weight.stride()[1:]
    if packed_transposed is not None:
        wn, wk = (1, width) if packed_transposed else (16, 1)
    default_tile = bm is None and bn is None
    bm = 32 if bm is None else bm
    bn = 128 if bn is None else bn
    if serial and default_tile and os.getenv("INKLING_RANK_TILES") == "1":
        if wk == 1 and width == 2304:
            bn = 256
        elif wn == 1:
            if width == 2304:
                bn = 64
            elif width == 1152:
                bm = 16
    tile = source.numel() // owners.numel()
    if (
        rank != 16
        or middle.size(-1) != 16
        or tile % bm
        or (packed_transposed is None and weight.stride(0) != width * rank)
    ):
        raise ValueError(
            "expected a rank-16 projection with a whole number of row blocks per tile"
        )
    if reuse_base and (base is None or not base.is_contiguous()):
        raise ValueError("in-place expansion requires a contiguous base output")
    out = base if reuse_base else middle.new_empty((rows, width))
    with torch.cuda.device(middle.device):
        _expand_rank16[(source.numel() // bm, triton.cdiv(width, bn))](
            middle,
            weight if packed is None else packed.codes,
            owners,
            source,
            base,
            out,
            width,
            tile,
            wn,
            wk,
            base.stride(0) if base is not None else 0,
            factor,
            base is not None,
            bm,
            bn,
            transpose,
            serial,
            middle.ndim == 2,
            None if packed is None else packed.scales,
            None if packed is None else packed.gain,
            packed is not None,
            enable_fp_fusion=False,
        )
    return out


@triton.jit
def _sum_tiles(Partial, Bounds, Out, Width: tl.constexpr, Block: tl.constexpr):
    expert = tl.program_id(0)
    start = tl.load(Bounds + expert)
    end = tl.load(Bounds + expert + 1)
    col = tl.program_id(1) * Block + tl.arange(0, Block)
    total = tl.full((Block,), 0, tl.float32)
    for tile in range(start, end):
        val = tl.load(Partial + tile * Width + col, col < Width, 0)
        total += val
    tl.store(Out + expert * Width + col, total, col < Width)


def tile_gradient(partial, bounds):
    experts = bounds.numel() - 1
    width = partial.size(1) * partial.size(2)
    grad = partial.new_empty((experts, *partial.shape[1:]), dtype=torch.bfloat16)
    with torch.cuda.device(partial.device):
        _sum_tiles[(experts, triton.cdiv(width, 256))](
            partial, bounds, grad, width, 256, enable_fp_fusion=False
        )
    return grad


@lru_cache(maxsize=8)
def _projection_stream(device, parent):
    return torch.cuda.Stream(device=device)


@contextmanager
def pending_product(compute, operand, ends, overlap):
    """Return a callable that joins the optional side stream before use."""
    if not overlap:
        yield compute
        return
    parent = torch.cuda.current_stream(operand.device)
    side = _projection_stream(operand.device, parent.cuda_stream)
    side.wait_stream(parent)
    joined = False
    try:
        with torch.cuda.stream(side):
            operand.record_stream(side)
            ends.record_stream(side)
            result = compute()

        def ready():
            nonlocal joined
            parent.wait_stream(side)
            joined = True
            result.record_stream(parent)
            return result

        yield ready
    finally:
        if not joined:
            parent.wait_stream(side)


class TiledProjection(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        base,
        x,
        a,
        b,
        owners,
        slots,
        tile,
        source,
        factor,
        mode=None,
        bounds=None,
        ends=None,
        dx_master=None,
        fork_dx=False,
    ):
        ctx.packed_a = getattr(a, "_expansion_factor", None)
        ctx.packed_b = getattr(b, "_expansion_factor", None)
        ctx.fork_dx = fork_dx
        from native import current_trace

        ctx.dx_master = dx_master
        ctx.trace = current_trace() if dx_master is not None else None
        pending_base = callable(base)
        if x.dtype != torch.bfloat16 or (
            not pending_base and (base.dtype != torch.bfloat16 or base.stride(1) != 1)
        ):
            raise ValueError(
                "tiled projection requires BF16 input and a unit inner base stride"
            )
        pointer = (
            mode
            in (
                "pointer",
                "pointer-grad",
                "pointer-meta",
                "pointer-layout",
                "stream-grad",
                "ordered-grad",
            )
            and a.size(1) == 16
            and x.is_contiguous()
            and a.is_contiguous()
            and b.is_contiguous()
            and x.size(1) % 8 == 0
            and b.size(1) % 8 == 0
            and all(t.data_ptr() % 16 == 0 for t in (x, a, b))
        )
        ctx.stream_grad = (
            mode if pointer and mode in ("stream-grad", "ordered-grad") else None
        )
        ctx.fused_pointers = mode in (
            "pointer-meta",
            "pointer-layout",
            "stream-grad",
            "ordered-grad",
        )
        if pointer:
            from inkling_pointer import contract_rows

            middle = contract_rows(
                x, a, owners, source, tile, fused_pointers=ctx.fused_pointers
            )
        else:
            padded = pad_active_rows(x, source, tile)
            middle = torch.bmm(padded, a.index_select(0, owners).transpose(1, 2))
        ctx.pointer_grad = pointer and mode in (
            "pointer-grad",
            "pointer-meta",
            "pointer-layout",
            "stream-grad",
            "ordered-grad",
        )
        ctx.direct = (
            mode
            in (
                "direct",
                "serial",
                "pointer",
                "pointer-grad",
                "pointer-meta",
                "pointer-layout",
                "stream-grad",
                "ordered-grad",
            )
            and a.size(1) == 16
        )
        ctx.serial = mode in (
            "serial",
            "pointer",
            "pointer-grad",
            "pointer-meta",
            "pointer-layout",
            "stream-grad",
            "ordered-grad",
        )
        ctx.tile_sum = mode in (
            "tile-sum",
            "serial",
            "pointer",
            "pointer-grad",
            "pointer-meta",
            "pointer-layout",
            "stream-grad",
            "ordered-grad",
        )
        if pending_base:
            base = base()
        if ctx.direct:
            out = expand_active(
                middle,
                b,
                owners,
                source,
                x.size(0),
                base,
                factor,
                serial=ctx.serial,
                reuse_base=pending_base,
                packed=ctx.packed_b if ctx.serial else None,
            )
        else:
            delta = torch.bmm(middle, b.index_select(0, owners).transpose(1, 2))
            out = x.new_empty(base.shape)
            with torch.cuda.device(x.device):
                _finish[(x.size(0), triton.cdiv(out.size(1), 512))](
                    base,
                    delta,
                    slots,
                    out,
                    out.size(1),
                    base.stride(0),
                    factor,
                    512,
                    enable_fp_fusion=False,
                )
        ctx.save_for_backward(x, a, b, owners, slots, source, middle, bounds, ends)
        ctx.factor = factor
        return out

    @staticmethod
    def backward(ctx, dy):
        saved = ctx.saved_tensors
        if ctx.dx_master is None:
            return TiledProjection._gradients(ctx, dy, None, saved)
        from inkling_grouped import product
        from native import trace_launches

        ends = saved[-1]

        def compute():
            with trace_launches(ctx.trace) if ctx.trace is not None else nullcontext():
                return product(dy.contiguous(), ends, ctx.dx_master, True)

        with pending_product(compute, dy, ends, ctx.fork_dx) as base_dx:
            return TiledProjection._gradients(ctx, dy, base_dx, saved)

    @staticmethod
    def _gradients(ctx, dy, base_dx, saved):
        from inkling_grouped import tiled_weight_grad

        x, a, b, owners, slots, source, middle, bounds, ends = saved
        tile = middle.size(1)
        if ctx.tile_sum and bounds is None:
            ids = torch.arange(b.size(0) + 1, device=owners.device, dtype=owners.dtype)
            bounds = torch.searchsorted(owners, ids, out_int32=True)
        if ctx.pointer_grad:
            from inkling_pointer import contract_rows, weight_gradient

            scaled = (dy * ctx.factor).contiguous()

            def grad(wide, narrow, transposed):
                if ctx.stream_grad == "ordered-grad":
                    from inkling_pointer import ordered_gradient

                    return ordered_gradient(wide, narrow, ends, bounds, transposed)
                if ctx.stream_grad:
                    from inkling_device_adapter import weight_gradient as streamed

                    return streamed(
                        wide,
                        narrow,
                        ends,
                        transposed,
                        bounds=bounds,
                        block=128,
                        step=64,
                        swap=wide.size(1) >= 2304,
                    )
                return weight_gradient(
                    wide,
                    narrow,
                    owners,
                    source,
                    bounds,
                    transposed,
                    fused_pointers=ctx.fused_pointers,
                )

            db = grad(scaled, middle, False)
            d_mid = contract_rows(
                scaled, b.mT, owners, source, tile, fused_pointers=ctx.fused_pointers
            )
            da = grad(x, d_mid, True)
        else:
            d_out = pad_active_rows(dy, source, tile, ctx.factor)
            db = tiled_weight_grad(d_out, middle, owners, b.size(0), bounds)
            d_mid = torch.bmm(d_out, b.index_select(0, owners))
            da = tiled_weight_grad(
                d_mid, pad_active_rows(x, source, tile), owners, a.size(0), bounds
            )
        if base_dx is not None:
            dx = expand_active(
                d_mid,
                a.mT,
                owners,
                source,
                x.size(0),
                base=base_dx(),
                serial=ctx.serial,
                reuse_base=True,
                packed=ctx.packed_a if ctx.serial else None,
            )
        elif ctx.direct:
            dx = expand_active(
                d_mid,
                a.mT,
                owners,
                source,
                x.size(0),
                serial=ctx.serial,
                packed=ctx.packed_a if ctx.serial else None,
            )
        else:
            dx = (
                torch.bmm(d_mid, a.index_select(0, owners))
                .flatten(0, 1)
                .index_select(0, slots)
            )
        return (
            None if ctx.dx_master is not None else dy,
            dx,
            da,
            db,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )[: len(ctx.needs_input_grad)]

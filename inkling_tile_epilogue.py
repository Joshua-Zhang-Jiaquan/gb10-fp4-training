"""Assemble active LoRA rows into cuBLAS tiles and combine rounded BF16 products."""

import torch
import triton
import triton.language as tl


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


class TiledProjection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, base, x, a, b, owners, slots, tile, source, factor):
        if (
            base.dtype != torch.bfloat16
            or x.dtype != torch.bfloat16
            or base.stride(1) != 1
        ):
            raise ValueError(
                "tiled projection requires BF16 input and a unit inner base stride"
            )
        padded = pad_active_rows(x, source, tile)
        middle = torch.bmm(padded, a.index_select(0, owners).transpose(1, 2))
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
        ctx.save_for_backward(x, a, b, owners, slots, source, middle)
        ctx.factor = factor
        return out

    @staticmethod
    def backward(ctx, dy):
        from inkling_grouped import tiled_weight_grad

        x, a, b, owners, slots, source, middle = ctx.saved_tensors
        tile = middle.size(1)
        d_out = pad_active_rows(dy, source, tile, ctx.factor)
        db = tiled_weight_grad(d_out, middle, owners, b.size(0))
        d_mid = torch.bmm(d_out, b.index_select(0, owners))
        da = tiled_weight_grad(
            d_mid, pad_active_rows(x, source, tile), owners, a.size(0)
        )
        dx = (
            torch.bmm(d_mid, a.index_select(0, owners))
            .flatten(0, 1)
            .index_select(0, slots)
        )
        return dy, dx, da, db, None, None, None, None, None

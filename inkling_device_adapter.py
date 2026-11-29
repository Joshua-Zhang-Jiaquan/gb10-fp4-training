"""Device-scheduled BF16 expert LoRA, including tile-ordered FP32 weight gradients."""

import torch
import triton
import triton.language as tl

from inkling_adapter import row_product
from inkling_tile_epilogue import expand_active


@triton.jit
def _grad(
    Wide,
    Narrow,
    Ends,
    Out,
    Width: tl.constexpr,
    Transposed: tl.constexpr,
    Block: tl.constexpr,
    Step: tl.constexpr,
    Bounds=None,
    Padded: tl.constexpr = False,
    Swap: tl.constexpr = False,
):
    expert = tl.program_id(0)
    begin = tl.load(Ends + expert - 1, expert > 0, other=0)
    stop = tl.load(Ends + expert)
    col = tl.program_id(1) * Block + tl.arange(0, Block)
    rank = tl.arange(0, 16)
    row = tl.arange(0, Step)
    if Padded:
        narrow_begin = tl.load(Bounds + expert) * 128
    else:
        narrow_begin = begin
    if Swap:
        total = tl.full((16, Block), 0, tl.float32)
    else:
        total = tl.full((Block, 16), 0, tl.float32)
    for tile in range(tl.cdiv(stop - begin, 128)):
        if Swap:
            partial = tl.full((16, Block), 0, tl.float32)
        else:
            partial = tl.full((Block, 16), 0, tl.float32)
        for step in tl.static_range(128 // Step):
            pos = begin + tile * 128 + step * Step + row
            wide = tl.load(
                Wide + pos[None, :] * Width + col[:, None],
                (pos[None, :] < stop) & (col[:, None] < Width),
                0,
            )
            narrow = tl.load(
                Narrow
                + (narrow_begin + tile * 128 + step * Step + row)[:, None] * 16
                + rank[None, :],
                pos[:, None] < stop,
                0,
            )
            if Swap:
                partial = tl.dot(tl.trans(narrow), tl.trans(wide), partial)
            else:
                partial = tl.dot(wide, narrow, partial)
        total += partial
    if Swap:
        total = tl.trans(total)
    if Transposed:
        offset = rank[None, :] * Width + col[:, None]
    else:
        offset = col[:, None] * 16 + rank[None, :]
    tl.store(Out + expert * Width * 16 + offset, total, col[:, None] < Width)


def weight_gradient(
    wide, narrow, ends, transposed, *, bounds=None, block=64, step=32, swap=False
):
    width = wide.size(1)
    shape = (16, width) if transposed else (width, 16)
    out = wide.new_empty((ends.numel(), *shape))
    with torch.cuda.device(wide.device):
        _grad[(ends.numel(), triton.cdiv(width, block))](
            wide,
            narrow,
            ends,
            out,
            width,
            transposed,
            block,
            step,
            bounds,
            bounds is not None,
            swap,
        )
    return out


class DeviceProjection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, base, x, a, b, ends, owners, source, factor):
        with torch.cuda.device(x.device):
            middle = row_product(x, a, ends)
            y = expand_active(
                middle, b, owners, source, x.size(0), base, factor, serial=True
            )
        ctx.save_for_backward(x, a, b, ends, owners, source, middle)
        ctx.factor = factor
        return y

    @staticmethod
    def backward(ctx, dy):
        x, a, b, ends, owners, source, middle = ctx.saved_tensors
        with torch.cuda.device(x.device):
            scaled = (dy * ctx.factor).contiguous()
            db = weight_gradient(scaled, middle, ends, False)
            dmid = row_product(scaled, b.mT, ends)
            da = weight_gradient(x, dmid, ends, True)
            dx = expand_active(dmid, a.mT, owners, source, x.size(0), serial=True)
        return dy, dx, da, db, None, None, None, None

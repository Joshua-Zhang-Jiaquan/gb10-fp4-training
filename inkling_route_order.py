"""Invert the stable expert permutation without sorting unique indices again."""

import torch
import triton
import triton.language as tl


@triton.jit
def _invert(order, out, rows: tl.constexpr, block: tl.constexpr):
    i = tl.program_id(0) * block + tl.arange(0, block)
    target = tl.load(order + i, i < rows, 0)
    tl.store(out + target, i, i < rows)


def direct_inverse(order):
    out = torch.empty_like(order)
    if order.numel():
        with torch.cuda.device(order.device):
            _invert[(triton.cdiv(order.numel(), 256),)](order, out, order.numel(), 256)
    return out

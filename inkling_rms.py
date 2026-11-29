"""Fused row normalization for Inkling's frozen weighted and unweighted RMS norms."""

from functools import wraps

import torch
import triton
import triton.language as tl
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopRMSNorm,
    Inkling2LoopUnweightedRMSNorm,
)


@triton.jit
def _rms(
    x,
    weight,
    inv,
    y,
    width: tl.constexpr,
    eps: tl.constexpr,
    weighted: tl.constexpr,
    block: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, block)
    mask = col < width
    val = tl.load(x + row * width + col, mask, other=0).to(tl.float32)
    scale = tl.rsqrt(tl.sum(val * val, 0) / width + eps)
    tl.store(inv + row, scale)
    out = val * scale
    if weighted:
        out *= tl.load(weight + col, mask, other=0).to(tl.float32)
    tl.store(y + row * width + col, out, mask)


@triton.jit
def _rms_dx(
    x,
    weight,
    inv,
    dy,
    dx,
    width: tl.constexpr,
    weighted: tl.constexpr,
    block: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, block)
    mask = col < width
    i = row * width + col
    val = tl.load(x + i, mask, other=0).to(tl.float32)
    d = tl.load(dy + i, mask, other=0).to(tl.float32)
    if weighted:
        d *= tl.load(weight + col, mask, other=0).to(tl.float32)
    scale = tl.load(inv + row)
    dot = tl.sum(val * d, 0)
    correction = ((-0.5 * dot) * ((scale * scale) * scale)) / width
    tl.store(dx + i, d * scale + (2.0 * val) * correction, mask)


class FrozenRMS(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps):
        if (
            not x.is_cuda
            or not x.ndim
            or not x.numel()
            or x.shape[-1] > 8192
            or x.dtype not in (torch.bfloat16, torch.float32)
        ):
            raise ValueError(
                "expected nonempty CUDA BF16 or FP32 rows with width at most 8192"
            )
        if weight is not None and (
            weight.requires_grad
            or not weight.is_contiguous()
            or weight.device != x.device
            or weight.shape != (x.size(-1),)
            or weight.dtype not in (torch.bfloat16, torch.float32)
        ):
            raise ValueError(
                "expected a frozen contiguous BF16 or FP32 weight on the input device"
            )
        x = x.contiguous()
        width = x.shape[-1]
        rows = x.numel() // width
        y = torch.empty_like(x)
        inverse = x.new_empty(rows, dtype=torch.float32)
        with torch.cuda.device(x.device):
            _rms[(rows,)](
                x,
                weight,
                inverse,
                y,
                width,
                eps,
                weight is not None,
                triton.next_power_of_2(width),
                enable_fp_fusion=False,
            )
        ctx.save_for_backward(x, weight, inverse)
        return y

    @staticmethod
    def backward(ctx, dy):
        x, weight, inverse = ctx.saved_tensors
        width = x.shape[-1]
        dx = torch.empty_like(x)
        with torch.cuda.device(x.device):
            _rms_dx[(inverse.numel(),)](
                x,
                weight,
                inverse,
                dy.contiguous(),
                dx,
                width,
                weight is not None,
                triton.next_power_of_2(width),
                enable_fp_fusion=False,
            )
        return dx, None, None


def wrapped(module):
    original = module.forward
    weighted = isinstance(module, Inkling2LoopRMSNorm)
    eps = module.variance_epsilon if weighted else module.eps

    @wraps(original)
    def forward(hidden_states):
        x = hidden_states
        if (
            not x.is_cuda
            or not x.ndim
            or not x.numel()
            or x.shape[-1] > 8192
            or x.dtype not in (torch.float32, torch.bfloat16)
        ):
            return original(x)
        w = module.weight if weighted else None
        if w is not None and (
            w.requires_grad
            or not w.is_contiguous()
            or w.shape != (x.size(-1),)
            or w.device != x.device
            or w.dtype not in (torch.float32, torch.bfloat16)
        ):
            return original(x)
        return FrozenRMS.apply(x, w, eps)

    return forward


def set_fused_rms(model, enabled):
    for module in model.modules():
        if isinstance(module, (Inkling2LoopRMSNorm, Inkling2LoopUnweightedRMSNorm)):
            if enabled and not hasattr(module, "_rms_original"):
                module._rms_original = module.forward
                module.forward = wrapped(module)
            elif not enabled and hasattr(module, "_rms_original"):
                module.forward = module._rms_original
                del module._rms_original
    model.fused_rms = enabled

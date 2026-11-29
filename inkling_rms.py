"""Fused row normalization for Inkling's frozen weighted and unweighted RMS norms."""

import ctypes
from functools import cache, wraps
from pathlib import Path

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


@cache
def ordered_kernel():
    fn = ctypes.CDLL(
        str(Path(__file__).parent / "build/libinkling_ordered_rms.so")
    ).inkling_ordered_rms
    fn.argtypes = (
        [ctypes.c_void_p] * 5
        + [ctypes.c_int] * 2
        + [ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    )
    fn.restype = ctypes.c_int
    return fn


def launch_ordered(x, w, dy, inverse, eps, *, inverse_only=False):
    out = None if inverse_only else torch.empty_like(x)
    with torch.cuda.device(x.device):
        stream = torch.cuda.current_stream()
        operands = (x, w, dy, inverse, out)
        rc = ordered_kernel()(
            *(v.data_ptr() if v is not None else None for v in operands),
            inverse.numel(),
            x.size(-1),
            eps,
            x.dtype == torch.bfloat16,
            w is not None and w.dtype == torch.bfloat16,
            stream.cuda_stream,
        )
        if rc:
            raise RuntimeError(f"ordered RMS returned CUDA status {rc}")
        for v in operands:
            if v is not None:
                v.record_stream(stream)
    return out


class OrderedInverseRMS(torch.autograd.Function):
    """Leave the direct activation and inverse-scale paths as distinct autograd edges."""

    @staticmethod
    def forward(ctx, x, eps):
        inverse = x.new_empty((*x.shape[:-1], 1))
        launch_ordered(x, None, None, inverse, eps, inverse_only=True)
        ctx.save_for_backward(x, inverse)
        return inverse

    @staticmethod
    def backward(ctx, d_inverse):
        x, inverse = ctx.saved_tensors
        correction = ((-0.5 * d_inverse) * inverse.pow(3)) / x.size(-1)
        return (2.0 * x).mul_(correction), None


class OrderedRMS(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, eps):
        if not x.ndim or not x.numel():
            raise ValueError("expected nonempty RMS rows")
        rows = x.numel() // x.size(-1)
        if (
            not x.is_cuda
            or not x.is_contiguous()
            or x.dtype not in (torch.bfloat16, torch.float32)
            or rows < 16
            or x.size(-1) % 128
            or x.size(-1) > 4096
            or x.numel() >= (1 << 29)
        ):
            raise ValueError("unsupported contiguous RMS reduction geometry")
        if w is not None and (
            w.device != x.device
            or not w.is_contiguous()
            or w.requires_grad
            or w.shape != (x.size(-1),)
            or w.dtype not in (torch.bfloat16, torch.float32)
        ):
            raise ValueError("expected a frozen RMS weight on the input device")
        inverse = x.new_empty(rows, dtype=torch.float32)
        y = launch_ordered(x, w, None, inverse, eps)
        ctx.save_for_backward(x, w, inverse)
        return y

    @staticmethod
    def backward(ctx, dy):
        x, w, inverse = ctx.saved_tensors
        return launch_ordered(x, w, dy.contiguous(), inverse, 0.0), None, None


def wrapped(module, mode):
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
        if mode in ("ordered", "ordered-edges"):
            h = x.size(-1)
            if (
                not x.is_contiguous()
                or h % 128
                or h > 4096
                or x.numel() // h < 16
                or x.numel() >= (1 << 29)
            ):
                return original(x)
            if mode == "ordered-edges":
                xf = x.float()
                result = xf * OrderedInverseRMS.apply(xf, eps)
                if w is not None:
                    result = w * result
                return result.to(x.dtype)
            return OrderedRMS.apply(x, w, eps)
        return FrozenRMS.apply(x, w, eps)

    return forward


def set_fused_rms(model, enabled):
    for module in model.modules():
        if isinstance(module, (Inkling2LoopRMSNorm, Inkling2LoopUnweightedRMSNorm)):
            if hasattr(module, "_rms_original"):
                module.forward = module._rms_original
                del module._rms_original
            if enabled:
                module._rms_original = module.forward
                module.forward = wrapped(module, enabled)
    model.fused_rms = enabled

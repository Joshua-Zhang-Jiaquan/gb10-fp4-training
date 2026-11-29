"""Fused pointwise forward and backward for the frozen per-head L2 clip."""

import ctypes
from functools import cache, wraps
from pathlib import Path

import torch
import triton
import triton.language as tl
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopLogScaledL2Clip,
    Inkling2LoopScaledL2Clip,
)


@triton.jit
def _apply(
    Z,
    Norm,
    Gain,
    Inv,
    Dy,
    Dot,
    Out,
    Count,
    D: tl.constexpr,
    Threshold: tl.constexpr,
    Backward: tl.constexpr,
    B: tl.constexpr,
):
    idx = tl.program_id(0) * B + tl.arange(0, B)
    row = idx // D
    valid = idx < Count
    z = tl.load(Z + idx, valid, 0)
    gain = tl.load(Gain + row, valid, 0)
    if Backward:
        dy = tl.load(Dy + idx, valid, 0).to(tl.float32)
        inv = tl.load(Inv + row, valid, 0)
        norm = tl.load(Norm + row, valid, 0)
        dot = tl.load(Dot + row, valid, 0)
        d_inv = tl.where(inv * Threshold <= 1.0, dot, 0.0) * Threshold
        d_norm = -d_inv * (inv * inv)
        unit = tl.where(norm == 0, 0.0, tl.div_rn(z, norm))
        val = dy * gain + d_norm * unit
    else:
        val = z * gain
    tl.store(Out + idx, val, valid)


class HeadClip(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z, threshold, dtype):
        norm = torch.linalg.vector_norm(z, dim=-1, keepdim=True)
        inv = (norm + 1e-6).reciprocal()
        gain = (inv * threshold).clamp(max=1.0)
        out = torch.empty_like(z, dtype=dtype)
        ctx.threshold = threshold
        ctx.save_for_backward(z, norm, inv, gain)
        with torch.cuda.device(z.device):
            _apply[(triton.cdiv(z.numel(), 512),)](
                z,
                norm,
                gain,
                inv,
                None,
                None,
                out,
                z.numel(),
                z.size(-1),
                threshold,
                False,
                512,
                enable_fp_fusion=False,
            )
        return out

    @staticmethod
    def backward(ctx, dy):
        z, norm, inv, gain = ctx.saved_tensors
        dy = dy.contiguous()
        dot = (dy.float() * z).sum(-1, keepdim=True)
        dx = torch.empty_like(z)
        with torch.cuda.device(z.device):
            _apply[(triton.cdiv(z.numel(), 512),)](
                z,
                norm,
                gain,
                inv,
                dy,
                dot,
                dx,
                z.numel(),
                z.size(-1),
                ctx.threshold,
                True,
                512,
                enable_fp_fusion=False,
            )
        return dx, None, None


@cache
def native_kernel():
    fn = ctypes.CDLL(
        str(Path(__file__).parent / "build/libinkling_head_clip.so")
    ).inkling_clip_heads
    fn.argtypes = (
        [ctypes.c_void_p] * 4 + [ctypes.c_int] * 4 + [ctypes.c_float, ctypes.c_void_p]
    )
    fn.restype = ctypes.c_int
    return fn


def native_clip(x, scale, dy, threshold):
    width = x.size(-1)
    if (
        x.ndim != 4
        or not x.is_cuda
        or not x.is_contiguous()
        or x.dtype not in (torch.float32, torch.bfloat16)
        or width not in (16, 128)
        or x.numel() == 0
        or x.numel() >= (1 << 31)
        or scale.shape != x.shape[-2:]
        or scale.device != x.device
        or scale.dtype != torch.float32
        or not scale.is_contiguous()
        or scale.requires_grad
        or (
            dy is not None
            and (dy.shape != x.shape or dy.device != x.device or dy.dtype != x.dtype)
        )
    ):
        raise ValueError("unsupported head clip operands")
    dy = dy.contiguous() if dy is not None else None
    out = torch.empty_like(x)
    with torch.cuda.device(x.device):
        stream = torch.cuda.current_stream()
        rc = native_kernel()(
            x.data_ptr(),
            scale.data_ptr(),
            None if dy is None else dy.data_ptr(),
            out.data_ptr(),
            x.numel() // width,
            x.size(-2),
            width,
            x.dtype == torch.bfloat16,
            threshold,
            stream.cuda_stream,
        )
        if rc:
            raise RuntimeError(f"ordered head clip returned CUDA status {rc}")
        for t in (x, scale, dy):
            if t is not None:
                t.record_stream(stream)
    return out


class NativeHeadClip(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, scale, threshold):
        ctx.save_for_backward(x, scale)
        ctx.threshold = threshold
        return native_clip(x, scale, None, threshold)

    @staticmethod
    def backward(ctx, dy):
        x, scale = ctx.saved_tensors
        return native_clip(x, scale, dy, ctx.threshold), None, None


def wrapped(module, mode):
    original = module.forward
    log_scaled = isinstance(module, Inkling2LoopLogScaledL2Clip)
    threshold = module.l2_clip.threshold if log_scaled else module.threshold

    @wraps(original)
    def forward(hidden_states, position_ids=None):
        x = hidden_states
        if (
            not module.training
            or not torch.is_grad_enabled()
            or not x.is_cuda
            or not x.is_contiguous()
            or x.ndim != 4
            or not x.numel()
            or x.numel() >= (1 << 31)
            or x.dtype not in (torch.float32, torch.bfloat16)
        ):
            return original(x, position_ids)
        scale = module.scale.float()
        if (
            mode == "native"
            and x.size(-1) in (16, 128)
            and scale.is_contiguous()
            and not scale.requires_grad
        ):
            out = NativeHeadClip.apply(x, scale, threshold)
        else:
            out = HeadClip.apply(x.float() * scale, threshold, x.dtype)
        return module.log_scale(out, position_ids) if log_scaled else out

    return forward


def enable_head_clip(model, mode):
    for module in model.modules():
        if isinstance(module, (Inkling2LoopScaledL2Clip, Inkling2LoopLogScaledL2Clip)):
            module.forward = wrapped(module, mode)

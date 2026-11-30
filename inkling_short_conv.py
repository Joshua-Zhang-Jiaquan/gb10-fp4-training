"""Training kernels for Inkling's frozen four-tap depthwise causal convolution."""

import math
import os
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps

import torch
import triton
import triton.language as tl
from torch.nn import functional as F
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopShortConvolution,
    apply_mask_to_padding_states,
)

_timings = ContextVar("inkling_short_conv_backward_timings", default=None)


_JOINED = {"joined", "layout-joined", "tiled"}
_LAYOUT = {"layout-forward", "layout", "layout-joined", "tiled"}
_EDGES = {"edges", "layout"}
_FUSED = _EDGES | _JOINED
_MODES = _FUSED | {"dx", "forward", "layout-forward"}


@contextmanager
def measure_saved_weight_access():
    samples = []
    token = _timings.set(samples)
    try:
        yield samples
    finally:
        _timings.reset(token)


@triton.jit
def _conv_forward(
    x,
    weight,
    residual,
    y,
    length: tl.constexpr,
    channels: tl.constexpr,
    xs: tl.constexpr,
    rs: tl.constexpr,
    ws: tl.constexpr,
    fused: tl.constexpr,
    inv_norm: tl.constexpr,
    block: tl.constexpr,
):
    row = tl.program_id(0)
    batch, time = row // length, row % length
    c = tl.program_id(1) * block + tl.arange(0, block)
    value = tl.full((block,), 0, tl.float32)
    for k in tl.static_range(4):
        t = time + k - 3
        state = tl.load(
            x + batch * xs[0] + t * xs[1] + c * xs[2], (c < channels) & (t >= 0), 0
        ).to(tl.float32)
        tap = tl.load(weight + c * ws[0] + k * ws[2], c < channels, 0)
        value = tl.fma(state, tap, value)
    if fused:
        skip = tl.load(
            residual + batch * rs[0] + time * rs[1] + c * rs[2], c < channels, 0
        ).to(tl.float32)
        value = (value + skip) * inv_norm
    tl.store(y + row * channels + c, value, c < channels)


@triton.jit
def _conv_transpose(
    x,
    weight,
    skip,
    y,
    length: tl.constexpr,
    channels: tl.constexpr,
    xs: tl.constexpr,
    rs: tl.constexpr,
    ws: tl.constexpr,
    fused: tl.constexpr,
    inv_norm: tl.constexpr,
    bt: tl.constexpr,
    bc: tl.constexpr,
):
    b = tl.program_id(2)
    t = tl.program_id(1) * bt + tl.arange(0, bt)
    c = tl.program_id(0) * bc + tl.arange(0, bc)
    valid = (t[:, None] < length) & (c[None, :] < channels)
    value = tl.full((bt, bc), 0, tl.float32)
    for k in tl.static_range(4):
        start = t + k - 3
        state = tl.load(
            x + b * xs[0] + start[:, None] * xs[1] + c[None, :] * xs[2],
            valid & (start[:, None] >= 0),
            0,
        ).to(tl.float32)
        tap = tl.load(weight + c * ws[0] + k * ws[2], c < channels, 0)
        value = tl.fma(state, tap[None, :], value)
    if fused:
        residual = tl.load(
            skip + b * rs[0] + t[:, None] * rs[1] + c[None, :] * rs[2], valid, 0
        ).to(tl.float32)
        value = (value + residual) * inv_norm
    tl.store(
        y + b * length * channels + c[:, None] * length + t[None, :],
        tl.trans(value),
        tl.trans(valid),
    )


@triton.jit
def _conv_dx(
    dy,
    weight,
    dx,
    dskip,
    length: tl.constexpr,
    channels: tl.constexpr,
    db: tl.constexpr,
    dt: tl.constexpr,
    dc: tl.constexpr,
    wc: tl.constexpr,
    wk: tl.constexpr,
    block: tl.constexpr,
    fused: tl.constexpr,
    joined: tl.constexpr,
    inv_norm: tl.constexpr,
):
    token = tl.program_id(0)
    time = token % length
    batch = token // length
    c = tl.program_id(1) * block + tl.arange(0, block)
    value = tl.full((block,), 0, tl.float32)
    for k in tl.static_range(4):
        t = time + 3 - k
        grad = tl.load(
            dy + batch * db + t * dt + c * dc, (c < channels) & (t < length), other=0
        )
        if fused:
            grad = grad.to(tl.float32) * inv_norm
        tap = tl.load(weight + c * wc + k * wk, c < channels, other=0)
        value = tl.fma(grad, tap, value)
    if fused:
        skip = (
            tl.load(dy + batch * db + time * dt + c * dc, c < channels, 0).to(
                tl.float32
            )
            * inv_norm
        )
        if joined:
            value = value + skip
        else:
            tl.store(dskip + token * channels + c, skip, c < channels)
    tl.store(dx + token * channels + c, value, c < channels)


@triton.jit
def _conv_dx_transpose(
    dy,
    w,
    dx,
    length: tl.constexpr,
    channels: tl.constexpr,
    ds: tl.constexpr,
    ws: tl.constexpr,
    inv_norm: tl.constexpr,
    bt: tl.constexpr,
    bc: tl.constexpr,
):
    batch = tl.program_id(2)
    time = tl.program_id(1) * bt + tl.arange(0, bt)
    c = tl.program_id(0) * bc + tl.arange(0, bc)
    value = tl.full((bc, bt), 0, tl.float32)
    skip = tl.full((bc, bt), 0, tl.float32)
    base = dy + batch * ds[0] + c[:, None] * ds[2]
    for k in tl.static_range(4):
        t = time + 3 - k
        g = (
            tl.load(
                base + t[None, :] * ds[1],
                (t[None, :] < length) & (c[:, None] < channels),
                0,
            ).to(tl.float32)
            * inv_norm
        )
        tap = tl.load(w + c * ws[0] + k * ws[2], c < channels, 0)
        value = tl.fma(g, tap[:, None], value)
        if k == 3:
            skip = g
    value = value + skip
    valid = (time[:, None] < length) & (c[None, :] < channels)
    tl.store(
        dx + (batch * length + time[:, None]) * channels + c[None, :],
        tl.trans(value),
        valid,
    )


class FrozenCausalConv(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, mode="dx", residual=None, dtype=None):
        if (
            x.ndim != 3
            or not x.is_cuda
            or x.numel() == 0
            or x.dtype
            not in (
                (torch.bfloat16, torch.float32) if mode in _JOINED else (torch.float32,)
            )
            or weight.device != x.device
            or weight.dtype != torch.float32
            or weight.requires_grad
            or weight.shape != (x.size(-1), 1, 4)
        ):
            raise ValueError(
                "expected supported floating CUDA input [B,T,C] and frozen FP32 weights [C,1,4]"
            )
        if mode not in _MODES:
            raise ValueError("unknown four-tap convolution mode")
        fused = mode in _FUSED
        if fused and dtype not in (torch.float32, torch.bfloat16):
            raise ValueError("expected a BF16 or FP32 residual output")
        if mode in _EDGES and (
            residual is None
            or residual.shape != x.shape
            or residual.device != x.device
            or residual.dtype != torch.float32
        ):
            raise ValueError("expected a matching FP32 residual")
        ctx.mode = mode
        ctx.save_for_backward(weight)
        ctx.samples = _timings.get()
        if mode != "dx":
            b, t, c = x.shape
            skip = residual if mode in _EDGES else x
            if mode in _LAYOUT:
                # Downstream reductions see time-adjacent storage in the reference.
                y = torch.empty(
                    (b, c, t), device=x.device, dtype=dtype if fused else x.dtype
                ).transpose(1, 2)
                with torch.cuda.device(x.device):
                    _conv_transpose[(triton.cdiv(c, 64), triton.cdiv(t, 16), b)](
                        x,
                        weight,
                        skip,
                        y,
                        t,
                        c,
                        x.stride(),
                        skip.stride(),
                        weight.stride(),
                        fused,
                        1 / math.sqrt(5),
                        16,
                        64,
                        enable_fp_fusion=False,
                    )
                return y
            y = torch.empty(x.shape, device=x.device, dtype=dtype if fused else x.dtype)
            with torch.cuda.device(x.device):
                _conv_forward[(b * t, triton.cdiv(c, 256))](
                    x,
                    weight,
                    skip,
                    y,
                    t,
                    c,
                    x.stride(),
                    skip.stride(),
                    weight.stride(),
                    fused,
                    1 / math.sqrt(5),
                    256,
                    enable_fp_fusion=False,
                )
            return y
        return F.conv1d(x.transpose(1, 2), weight, padding=3, groups=x.shape[-1])[
            :, :, : x.shape[1]
        ].transpose(1, 2)

    @staticmethod
    def backward(ctx, dy):
        samples = ctx.samples
        if samples is not None:
            begin, ready, end = (torch.cuda.Event(enable_timing=True) for _ in range(3))
            begin.record()
        (weight,) = ctx.saved_tensors
        if samples is not None:
            ready.record()
        batch, length, channels = dy.shape
        # Keep the combined gradient in FP32 until autograd converts it for the caller.
        dx = dy.new_empty(dy.shape, dtype=torch.float32)
        dskip = (
            dy.new_empty(dy.shape, dtype=torch.float32) if ctx.mode in _EDGES else None
        )
        with torch.cuda.device(dy.device):
            if ctx.mode == "tiled":
                _conv_dx_transpose[
                    (triton.cdiv(channels, 64), triton.cdiv(length, 16), batch)
                ](
                    dy,
                    weight,
                    dx,
                    length,
                    channels,
                    dy.stride(),
                    weight.stride(),
                    1 / math.sqrt(5),
                    16,
                    64,
                    enable_fp_fusion=False,
                )
            else:
                _conv_dx[(batch * length, triton.cdiv(channels, 256))](
                    dy,
                    weight,
                    dx,
                    dskip,
                    length,
                    channels,
                    *dy.stride(),
                    weight.stride(0),
                    weight.stride(2),
                    256,
                    ctx.mode in _FUSED,
                    ctx.mode in _JOINED,
                    1 / math.sqrt(5),
                    enable_fp_fusion=False,
                )
        if samples is not None:
            end.record()
            samples.append((begin, ready, end))
        return (dx, None, None, dskip, None)[: len(ctx.needs_input_grad)]


def training_forward(module, mode="dx"):
    original = module.forward

    @wraps(original)
    def forward(
        hidden_states,
        dynamic_input=None,
        cache=None,
        conv_mask=None,
        cache_offset=0,
        **kwargs,
    ):
        if (
            not module.training
            or not torch.is_grad_enabled()
            or cache is not None
            or kwargs.get("past_key_values") is not None
            or kwargs.get("seq_idx") is not None
            or module.conv_kernel_size != 4
            or not hidden_states.is_cuda
        ):
            return original(
                hidden_states, dynamic_input, cache, conv_mask, cache_offset, **kwargs
            )
        weight = module.conv1d.weight
        if (
            weight.requires_grad
            or weight.dtype != torch.float32
            or module.conv1d.bias is not None
        ):
            return original(
                hidden_states, dynamic_input, cache, conv_mask, cache_offset, **kwargs
            )
        supported = hidden_states.dtype in (torch.bfloat16, torch.float32)
        if mode in _JOINED and conv_mask is None and supported:
            return FrozenCausalConv.apply(
                hidden_states, weight, mode, None, hidden_states.dtype
            )
        residual = hidden_states.float()
        x = apply_mask_to_padding_states(residual, conv_mask)
        if mode in _FUSED and supported:
            return FrozenCausalConv.apply(
                x,
                weight,
                "layout" if mode in _LAYOUT else "edges",
                residual,
                hidden_states.dtype,
            )
        result = FrozenCausalConv.apply(
            x, weight, mode if mode in ("forward", "layout-forward") else "dx"
        )
        return ((result + residual) / math.sqrt(5)).to(hidden_states.dtype)

    return forward


def set_short_conv(model, mode):
    if mode is not None and mode not in _MODES:
        raise ValueError("unsupported INKLING_SHORT_CONV training mode")
    for module in model.modules():
        if isinstance(module, Inkling2LoopShortConvolution):
            if hasattr(module, "_short_conv_original"):
                module.forward = module._short_conv_original
                del module._short_conv_original
            if mode is not None:
                module._short_conv_original = module.forward
                module.forward = training_forward(module, mode)


def enable_short_conv_dx(model):
    set_short_conv(model, os.environ.get("INKLING_SHORT_CONV", "dx"))

"""Experimental frozen four-tap dynamic K/V convolution. Full training replay diverges at step two."""

from functools import wraps

import torch
import triton
import triton.language as tl
from torch.nn import functional as F
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopDynamicShortConvolution,
)


@triton.jit
def _dynamic_taps(
    x,
    static,
    dynamic,
    y,
    length: tl.constexpr,
    channels: tl.constexpr,
    heads: tl.constexpr,
    xs: tl.constexpr,
    ss: tl.constexpr,
    ds: tl.constexpr,
    order: tl.constexpr,
    block: tl.constexpr,
):
    row = tl.program_id(0)
    batch, time = row // length, row % length
    c = tl.program_id(1) * block + tl.arange(0, block)
    head = c // (channels // heads)
    current = x + batch * xs[0] + time * xs[1] + c * xs[2]
    residual = tl.load(current, c < channels, 0).to(tl.float32)
    products = ()
    for k in tl.static_range(4):
        base = tl.load(static + k * ss[0] + c * ss[1], c < channels, 0)
        delta = tl.load(
            dynamic + batch * ds[0] + time * ds[1] + head * ds[2] + k * ds[3],
            c < channels,
            0,
        )
        state = tl.load(current - k * xs[1], (c < channels) & (time >= k), 0).to(
            tl.float32
        )
        products += ((base + delta) * state,)
    if order == 0:
        value = ((products[0] + products[1]) + products[2]) + products[3]
    elif order == 1:
        value = (products[0] + products[1]) + (products[2] + products[3])
    else:
        value = (products[0] + products[2]) + (products[1] + products[3])
    tl.store(y + row * channels + c, (value + residual) * (1.0 / 3.0), c < channels)


def fused(x, static, dynamic, order, block):
    batch, length, channels = x.shape
    out = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    _dynamic_taps[(batch * length, triton.cdiv(channels, block))](
        x,
        static,
        dynamic,
        out,
        length,
        channels,
        dynamic.size(2),
        x.stride(),
        static.stride(),
        dynamic.stride(),
        order,
        block,
        enable_fp_fusion=False,
    )
    return out


@triton.jit
def _dx(
    dy,
    static,
    dynamic,
    dx,
    length: tl.constexpr,
    channels: tl.constexpr,
    heads: tl.constexpr,
    ys: tl.constexpr,
    ss: tl.constexpr,
    ds: tl.constexpr,
    block: tl.constexpr,
):
    row = tl.program_id(0)
    b, t = row // length, row % length
    c = tl.program_id(1) * block + tl.arange(0, block)
    head = c // (channels // heads)
    value = tl.full((block,), 0, tl.float32)
    residual = tl.load(dy + b * ys[0] + t * ys[1] + c * ys[2], c < channels, 0).to(
        tl.float32
    ) * (1.0 / 3.0)
    for lag in tl.static_range(4):
        qt = t + lag
        valid = (qt < length) & (c < channels)
        g = tl.load(dy + b * ys[0] + qt * ys[1] + c * ys[2], valid, 0).to(
            tl.float32
        ) * (1.0 / 3.0)
        w = tl.load(static + lag * ss[0] + c * ss[1], valid, 0) + tl.load(
            dynamic + b * ds[0] + qt * ds[1] + head * ds[2] + lag * ds[3], valid, 0
        )
        value += g * w
    tl.store(dx + row * channels + c, value + residual, c < channels)


class DynamicTaps(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, static, dynamic):
        ctx.save_for_backward(x, static, dynamic)
        with torch.cuda.device(x.device):
            return fused(x, static, dynamic, 0, 256)

    @staticmethod
    def backward(ctx, dy):
        x, static, dynamic = ctx.saved_tensors
        b, t, c = x.shape
        heads = dynamic.size(2)
        dx = torch.empty(x.shape, device=x.device, dtype=torch.float32)
        with torch.cuda.device(x.device):
            _dx[(b * t, triton.cdiv(c, 256))](
                dy,
                static,
                dynamic,
                dx,
                t,
                c,
                heads,
                dy.stride(),
                static.stride(),
                dynamic.stride(),
                256,
                enable_fp_fusion=False,
            )
        windows = (
            F.pad(x.float().transpose(1, 2), (3, 0))
            .unfold(-1, 4, 1)
            .flip(-1)
            .transpose(1, 2)
            .reshape(b, t, heads, -1, 4)
        )
        grad = (dy.float() / 3).reshape(b, t, heads, -1, 1)
        dd = (grad * windows).sum(-2)
        return dx, None, dd


def _wrap(module):
    original = module.forward

    @wraps(original)
    def forward(
        hidden_states,
        dynamic_input,
        cache=None,
        conv_mask=None,
        cache_offset=0,
        **kwargs,
    ):
        x = hidden_states
        if not (
            module.training
            and torch.is_grad_enabled()
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and x.numel()
            and x.is_contiguous()
            and cache is None
            and conv_mask is None
            and kwargs.get("seq_idx") is None
            and kwargs.get("past_key_values") is None
            and module.conv_kernel_size == 4
        ):
            return original(
                hidden_states, dynamic_input, cache, conv_mask, cache_offset, **kwargs
            )
        static = module.static_weight
        if static.requires_grad:
            return original(
                hidden_states, dynamic_input, cache, conv_mask, cache_offset, **kwargs
            )
        d = (
            module.weight_proj(dynamic_input)
            .float()
            .view(*x.shape[:2], module.num_heads, 4)
        )
        return DynamicTaps.apply(x, static.float(), d)

    return forward


def enable_dynamic_taps(model):
    for module in model.modules():
        if isinstance(module, Inkling2LoopDynamicShortConvolution):
            module.forward = _wrap(module)

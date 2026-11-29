"""Input gradient of Inkling's frozen, four-tap depthwise causal convolution."""

import math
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


@contextmanager
def measure_saved_weight_access():
    samples = []
    token = _timings.set(samples)
    try:
        yield samples
    finally:
        _timings.reset(token)


@triton.jit
def _conv_dx(
    dy,
    weight,
    dx,
    length: tl.constexpr,
    channels: tl.constexpr,
    db: tl.constexpr,
    dt: tl.constexpr,
    dc: tl.constexpr,
    wc: tl.constexpr,
    wk: tl.constexpr,
    block: tl.constexpr,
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
        tap = tl.load(weight + c * wc + k * wk, c < channels, other=0)
        value = tl.fma(grad, tap, value)
    tl.store(dx + token * channels + c, value, c < channels)


class FrozenCausalConv(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight):
        if (
            x.ndim != 3
            or not x.is_cuda
            or x.numel() == 0
            or x.dtype != torch.float32
            or weight.device != x.device
            or weight.dtype != x.dtype
            or weight.requires_grad
            or weight.shape != (x.size(-1), 1, 4)
        ):
            raise ValueError(
                "expected CUDA FP32 input [B,T,C] and frozen FP32 weights [C,1,4]"
            )
        ctx.save_for_backward(weight)
        ctx.samples = _timings.get()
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
        dx = dy.new_empty(dy.shape)
        with torch.cuda.device(dy.device):
            _conv_dx[(batch * length, triton.cdiv(channels, 256))](
                dy,
                weight,
                dx,
                length,
                channels,
                *dy.stride(),
                weight.stride(0),
                weight.stride(2),
                256,
            )
        if samples is not None:
            end.record()
            samples.append((begin, ready, end))
        return dx, None


def training_forward(module):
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
        residual = hidden_states.float()
        x = apply_mask_to_padding_states(residual, conv_mask)
        result = FrozenCausalConv.apply(x, weight)
        return ((result + residual) / math.sqrt(5)).to(hidden_states.dtype)

    return forward


def enable_short_conv_dx(model):
    for module in model.modules():
        if isinstance(module, Inkling2LoopShortConvolution):
            module.forward = training_forward(module)

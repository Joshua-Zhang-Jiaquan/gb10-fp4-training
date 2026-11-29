"""Fused FP32 output mixing for Inkling's message gates."""

from functools import wraps

import torch
import triton
import triton.language as tl
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopMessageGate,
)
from triton.language.extra.cuda import libdevice


@triton.jit
def _mix(
    F,
    G,
    H,
    M,
    Dy,
    Y,
    Df,
    Dg,
    Dh,
    Dm,
    N,
    Backward: tl.constexpr,
    TanhGrad: tl.constexpr,
    Block: tl.constexpr,
):
    i = tl.program_id(0) * Block + tl.arange(0, Block)
    mask = i < N
    f = tl.load(F + i, mask, 0)
    g = tl.load(G + i, mask, 0)
    h = tl.load(H + i, mask, 0)
    m = tl.load(M + i, mask, 0)
    if Backward:
        dy = tl.load(Dy + i, mask, 0)
        df, dg = -(dy * h), dy * m
        if TanhGrad:
            df *= tl.fma(-f, f, 1.0)
            dg *= tl.fma(-g, g, 1.0)
        tl.store(Df + i, df, mask)
        tl.store(Dg + i, dg, mask)
        tl.store(Dh + i, dy * (1.0 - f), mask)
        tl.store(Dm + i, dy * g, mask)
    else:
        tl.store(Y + i, (1.0 - f) * h + g * m, mask)


class GateMix(torch.autograd.Function):
    @staticmethod
    def forward(ctx, forget, gain, hidden, message, tanh_grad=False):
        ctx.tanh_grad = tanh_grad
        if tanh_grad:
            forget, gain = forget.tanh(), gain.tanh()
        inputs = tuple(x.contiguous() for x in (forget, gain, hidden, message))
        ctx.save_for_backward(*inputs)
        out = torch.empty_like(inputs[0])
        n = out.numel()
        with torch.cuda.device(out.device):
            _mix[(triton.cdiv(n, 512),)](
                *inputs,
                None,
                out,
                None,
                None,
                None,
                None,
                n,
                False,
                tanh_grad,
                512,
                enable_fp_fusion=False,
            )
        return out

    @staticmethod
    def backward(ctx, dy):
        inputs = ctx.saved_tensors
        grads = tuple(torch.empty_like(x) for x in inputs)
        n = dy.numel()
        with torch.cuda.device(dy.device):
            _mix[(triton.cdiv(n, 512),)](
                *inputs,
                dy.contiguous(),
                None,
                *grads,
                n,
                True,
                ctx.tanh_grad,
                512,
                enable_fp_fusion=False,
            )
        return (*grads, None)[: len(ctx.needs_input_grad)]


@triton.jit
def _strided_mix(
    F,
    G,
    H,
    M,
    Dy,
    Y,
    Df,
    Dg,
    Dh,
    Dm,
    Tokens: tl.constexpr,
    Width: tl.constexpr,
    HS: tl.constexpr,
    MS: tl.constexpr,
    DS: tl.constexpr,
    Backward: tl.constexpr,
    Block: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * Block + tl.arange(0, Block)
    valid = col < Width
    flat = row.to(tl.int64) * Width + col
    batch, token = row // Tokens, row % Tokens
    forget = libdevice.tanh(tl.load(F + flat, valid, 0))
    gain = libdevice.tanh(tl.load(G + flat, valid, 0))
    hidden = tl.load(H + batch * HS[0] + token * HS[1] + col * HS[2], valid, 0)
    message = tl.load(M + batch * MS[0] + token * MS[1] + col * MS[2], valid, 0)
    if Backward:
        dy = tl.load(Dy + batch * DS[0] + token * DS[1] + col * DS[2], valid, 0)
        tl.store(Df + flat, -(dy * hidden) * tl.fma(-forget, forget, 1.0), valid)
        tl.store(Dg + flat, (dy * message) * tl.fma(-gain, gain, 1.0), valid)
        tl.store(Dh + flat, dy * (1.0 - forget), valid)
        tl.store(Dm + flat, dy * gain, valid)
    else:
        tl.store(Y + flat, (1.0 - forget) * hidden + gain * message, valid)


class StridedGateMix(torch.autograd.Function):
    """Recompute tanh from the frozen branch outputs while reading original state strides."""

    @staticmethod
    def forward(ctx, forget, gain, hidden, message):
        forget, gain = forget.contiguous(), gain.contiguous()
        batch, tokens, width = hidden.shape
        out = torch.empty_like(forget)
        grid = (batch * tokens, triton.cdiv(width, 512))
        with torch.cuda.device(hidden.device):
            _strided_mix[grid](
                forget,
                gain,
                hidden,
                message,
                None,
                out,
                None,
                None,
                None,
                None,
                tokens,
                width,
                hidden.stride(),
                message.stride(),
                (0, 0, 0),
                False,
                512,
                enable_fp_fusion=False,
            )
        ctx.save_for_backward(forget, gain, hidden, message)
        return out

    @staticmethod
    def backward(ctx, dy):
        forget, gain, hidden, message = ctx.saved_tensors
        batch, tokens, width = dy.shape
        grads = tuple(torch.empty_like(forget) for _ in range(4))
        with torch.cuda.device(dy.device):
            _strided_mix[(batch * tokens, triton.cdiv(width, 512))](
                forget,
                gain,
                hidden,
                message,
                dy,
                None,
                *grads,
                tokens,
                width,
                hidden.stride(),
                message.stride(),
                dy.stride(),
                True,
                512,
                enable_fp_fusion=False,
            )
        return grads


def gate_norm(norm, x, edges):
    if not edges or x.stride(-1) != 1:
        return norm(x)
    from inkling_rms import OrderedApply, OrderedInverseRMS

    x = x.contiguous()
    inverse = OrderedInverseRMS.apply(x, norm.eps, True)
    return OrderedApply.apply(x, inverse, None, x.dtype)


def wrapped(module, mode):
    original = module.forward

    @wraps(original)
    def forward(hidden_states, message):
        h = hidden_states.size(-1)
        if (
            not hidden_states.is_cuda
            or message.shape != hidden_states.shape
            or h % 128
            or h > 4096
            or hidden_states.numel() // h < 16
            or hidden_states.numel() >= 1 << 28
        ):
            return original(hidden_states, message)
        hidden, message = hidden_states.float(), message.float()
        edges = mode == "edges"
        states = torch.cat(
            (
                gate_norm(module.norm, hidden, edges),
                gate_norm(module.norm, message, edges),
            ),
            -1,
        )
        low = module.down_proj(states.to(module.down_proj.weight.dtype)).float()
        forget, gain = module.forget_gate_proj(low), module.message_gate_proj(low)
        if (
            mode == "strided"
            and hidden.ndim == 3
            and forget.dtype == gain.dtype == torch.float32
        ):
            return StridedGateMix.apply(forget, gain, hidden, message)
        if (
            mode in ("edges", "derivative")
            and forget.dtype == gain.dtype == torch.float32
        ):
            return GateMix.apply(forget, gain, hidden, message, True)
        forget, gain = forget.tanh(), gain.tanh()
        if forget.dtype != torch.float32 or gain.dtype != torch.float32:
            return (1 - forget) * hidden + gain * message
        return GateMix.apply(forget, gain, hidden, message)

    return forward


def set_message_mix(model, enabled):
    for module in model.modules():
        if isinstance(module, Inkling2LoopMessageGate):
            if hasattr(module, "_mix_original"):
                module.forward = module._mix_original
                del module._mix_original
            if enabled:
                module._mix_original = module.forward
                module.forward = wrapped(module, enabled)
    model.message_mix = enabled

"""Fused FP32 output mixing for Inkling's message gates."""

from functools import wraps

import torch
import triton
import triton.language as tl
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopMessageGate,
)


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

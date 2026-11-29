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
    F, G, H, M, Dy, Y, Df, Dg, Dh, Dm, N, Backward: tl.constexpr, Block: tl.constexpr
):
    i = tl.program_id(0) * Block + tl.arange(0, Block)
    mask = i < N
    f = tl.load(F + i, mask, 0)
    g = tl.load(G + i, mask, 0)
    h = tl.load(H + i, mask, 0)
    m = tl.load(M + i, mask, 0)
    if Backward:
        dy = tl.load(Dy + i, mask, 0)
        tl.store(Df + i, -(dy * h), mask)
        tl.store(Dg + i, dy * m, mask)
        tl.store(Dh + i, dy * (1.0 - f), mask)
        tl.store(Dm + i, dy * g, mask)
    else:
        tl.store(Y + i, (1.0 - f) * h + g * m, mask)


class GateMix(torch.autograd.Function):
    @staticmethod
    def forward(ctx, forget, gain, hidden, message):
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
                512,
                enable_fp_fusion=False,
            )
        return grads


def wrapped(module):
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
        states = torch.cat((module.norm(hidden), module.norm(message)), -1)
        low = module.down_proj(states.to(module.down_proj.weight.dtype)).float()
        forget = torch.tanh(module.forget_gate_proj(low))
        gain = torch.tanh(module.message_gate_proj(low))
        if forget.dtype != torch.float32 or gain.dtype != torch.float32:
            return (1 - forget) * hidden + gain * message
        return GateMix.apply(forget, gain, hidden, message)

    return forward


def set_message_mix(model, enabled):
    for module in model.modules():
        if isinstance(module, Inkling2LoopMessageGate):
            if enabled and not hasattr(module, "_mix_original"):
                module._mix_original = module.forward
                module.forward = wrapped(module)
            elif not enabled and hasattr(module, "_mix_original"):
                module.forward = module._mix_original
                del module._mix_original
    model.message_mix = enabled

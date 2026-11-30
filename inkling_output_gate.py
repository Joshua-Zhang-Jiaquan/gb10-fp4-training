"""Fuse the BF16 attention output gate around the two native projections."""

from functools import lru_cache, wraps

import torch
import triton
import triton.language as tl
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopGatedOutputProjection,
)


@lru_cache(maxsize=8)
def sigmoid_table(device):
    with torch.cuda.device(device), torch.no_grad():
        values = (
            torch.arange(65536, device=device, dtype=torch.int32)
            .to(torch.uint16)
            .view(torch.bfloat16)
        )
        table = values.float().sigmoid()
        stream = torch.cuda.current_stream()
        event = stream.record_event()
        return table, stream, event


@triton.jit
def _gate(
    x,
    logits,
    table,
    dy,
    out,
    dlogits,
    count: tl.constexpr,
    backward: tl.constexpr,
    block: tl.constexpr,
):
    i = tl.program_id(0) * block + tl.arange(0, block)
    ok = i < count
    code = tl.load(logits + i, ok, 0).to(tl.uint16, bitcast=True).to(tl.int32)
    s = tl.load(table + code)
    v = tl.load(x + i, ok, 0).to(tl.float32)
    if backward:
        grad = tl.load(dy + i, ok, 0).to(tl.float32)
        tl.store(dlogits + i, ((grad * v) * (1.0 - s)) * s, ok)
        v = grad
    tl.store(out + i, v * s, ok)


class AttentionOutputGate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, logits):
        if not (
            x.is_cuda
            and x.device == logits.device
            and x.dtype == logits.dtype == torch.bfloat16
            and x.shape == logits.shape
            and x.is_contiguous()
            and logits.is_contiguous()
            and x.numel()
        ):
            raise ValueError(
                "expected matching nonempty contiguous CUDA BF16 activations"
            )
        with torch.cuda.device(x.device):
            table, producer, event = sigmoid_table(x.device)
            stream = torch.cuda.current_stream()
            if producer != stream:
                stream.wait_event(event)
            out = torch.empty_like(x)
            _gate[(triton.cdiv(x.numel(), 512),)](
                x,
                logits,
                table,
                None,
                out,
                None,
                x.numel(),
                False,
                512,
                enable_fp_fusion=False,
            )
        ctx.save_for_backward(x, logits, table)
        return out

    @staticmethod
    def backward(ctx, dy):
        x, logits, table = ctx.saved_tensors
        dx = torch.empty_like(x)
        dl = torch.empty_like(logits)
        with torch.cuda.device(x.device):
            _gate[(triton.cdiv(x.numel(), 512),)](
                x,
                logits,
                table,
                dy.contiguous(),
                dx,
                dl,
                x.numel(),
                True,
                512,
                enable_fp_fusion=False,
            )
        return dx, dl


def _training_forward(module):
    original = module.forward

    @wraps(original)
    def forward(attn_output, hidden_states):
        if not (
            module.training
            and torch.is_grad_enabled()
            and attn_output.is_cuda
            and attn_output.dtype == torch.bfloat16
            and attn_output.numel()
            and attn_output.is_contiguous()
        ):
            return original(attn_output, hidden_states)
        logits = module.gate_proj(hidden_states)
        if (
            logits.dtype == torch.bfloat16
            and logits.shape == attn_output.shape
            and logits.is_contiguous()
        ):
            gated = AttentionOutputGate.apply(attn_output, logits)
        else:
            gated = (attn_output.float() * logits.float().sigmoid()).to(
                attn_output.dtype
            )
        return module.linear(gated)

    return forward


def enable_output_gate(model):
    for m in model.modules():
        if isinstance(m, Inkling2LoopGatedOutputProjection):
            m.forward = _training_forward(m)

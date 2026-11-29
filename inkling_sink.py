"""Pack learned sink logits and their gradients around ATen's FP32 softmax."""

from copy import copy

import torch
import triton
import triton.language as tl
from transformers.models.inkling2_loop import modeling_inkling2_loop as inkling


@triton.jit
def _pack(
    Scores,
    Bias,
    Mask,
    Sink,
    Out,
    H: tl.constexpr,
    Q: tl.constexpr,
    K: tl.constexpr,
    BS: tl.constexpr,
    MS: tl.constexpr,
    SS: tl.constexpr,
    Scale: tl.constexpr,
    Masked: tl.constexpr,
    WideMask: tl.constexpr,
    B: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    batch = row // (H * Q)
    head = (row // Q) % H
    query = row % Q
    col = tl.arange(0, B)
    valid = col < K
    score = tl.load(Scores + row * K + col, valid, 0).to(tl.float32)
    bias = tl.load(
        Bias + batch * BS[0] + head * BS[1] + query * BS[2] + col * BS[3], valid, 0
    ).to(tl.float32)
    value = (score * Scale).to(tl.bfloat16).to(tl.float32)
    value = (value + bias).to(tl.bfloat16).to(tl.float32)
    if Masked:
        mask = tl.load(
            Mask + batch * MS[0] + head * MS[1] + query * MS[2] + col * MS[3], valid, 0
        ).to(tl.float32)
        value += mask
        if not WideMask:
            value = value.to(tl.bfloat16).to(tl.float32)
    tl.store(Out + row * (K + 1) + col, value, valid)
    sink = tl.load(Sink + batch * SS[0] + head * SS[1] + query * SS[2]).to(tl.float32)
    tl.store(Out + row * (K + 1) + K, sink)


@triton.jit
def _pad_gradient(Dy, Out, K: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    i = tl.arange(0, B)
    dy = tl.load(Dy + row * K + i, i < K, 0).to(tl.float32)
    tl.store(Out + row * (K + 1) + i, dy, i < K)
    tl.store(Out + row * (K + 1) + K, 0.0)


@triton.jit
def _split_gradient(
    Grad, Ds, Db, Dk, K: tl.constexpr, Scale: tl.constexpr, B: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    i = tl.arange(0, B)
    v = tl.load(Grad + row * (K + 1) + i, i < K, 0).to(tl.bfloat16)
    tl.store(Db + row * K + i, v, i < K)
    tl.store(Ds + row * K + i, v.to(tl.float32) * Scale, i < K)
    tl.store(Dk + row, tl.load(Grad + row * (K + 1) + K))


class SinkSoftmax(torch.autograd.Function):
    @staticmethod
    def forward(ctx, scores, bias, mask, sinks, scale):
        n, h, q, k = scores.shape
        dims = (n, h, q, k + 1)
        logits = scores.new_empty(dims, dtype=torch.float32)
        mask = mask.expand_as(scores) if mask is not None else None
        with torch.cuda.device(scores.device):
            _pack[(n * h * q,)](
                scores.contiguous(),
                bias,
                mask,
                sinks,
                logits,
                h,
                q,
                k,
                bias.stride(),
                mask.stride() if mask is not None else (0, 0, 0, 0),
                sinks.stride(),
                scale,
                mask is not None,
                mask is not None and mask.dtype == torch.float32,
                triton.next_power_of_2(k),
                enable_fp_fusion=False,
            )
            prob = torch.softmax(logits, dim=-1)
        ctx.save_for_backward(prob)
        ctx.scale = scale
        return prob[..., :-1].to(scores.dtype)

    @staticmethod
    def backward(ctx, dy):
        (prob,) = ctx.saved_tensors
        k = dy.size(-1)
        grid = (dy.numel() // k,)
        block = triton.next_power_of_2(k)
        with torch.cuda.device(dy.device):
            grad = torch.empty_like(prob)
            _pad_gradient[grid](dy.contiguous(), grad, k, block)
            dlogits = torch.ops.aten._softmax_backward_data(
                grad, prob, -1, torch.float32
            )
            ds = torch.empty_like(dy, memory_format=torch.contiguous_format)
            db = torch.empty_like(ds)
            dk = dy.new_empty((*dy.shape[:-1], 1))
            _split_gradient[grid](
                dlogits, ds, db, dk, k, ctx.scale, block, enable_fp_fusion=False
            )
        return ds, db, None, dk, None


def sink_attention(
    module,
    query,
    key,
    value,
    attention_mask,
    scaling,
    dropout=0.0,
    position_bias=None,
    sinks=None,
    **kwargs,
):
    shape = (*query.shape[:-1], key.size(-2))
    if (
        not query.is_cuda
        or query.dtype != torch.bfloat16
        or key.dtype != query.dtype
        or value.dtype != query.dtype
        or query.size(-2) < 16
        or not 0 < key.size(-2) <= 2048
        or position_bias is None
        or position_bias.shape != shape
        or sinks is None
        or sinks.shape != (*shape[:-1], 1)
        or sinks.dtype != query.dtype
        or position_bias.dtype != query.dtype
        or (
            attention_mask is not None
            and (
                attention_mask.requires_grad
                or attention_mask.dtype not in (torch.float32, torch.bfloat16)
            )
        )
    ):
        return inkling.eager_attention_forward(
            module,
            query,
            key,
            value,
            attention_mask,
            scaling,
            dropout,
            position_bias,
            sinks,
            **kwargs,
        )
    k = inkling.repeat_kv(key, module.num_key_value_groups)
    v = inkling.repeat_kv(value, module.num_key_value_groups)
    scores = torch.matmul(query, k.transpose(2, 3))
    prob = SinkSoftmax.apply(scores, position_bias, attention_mask, sinks, scaling)
    prob = torch.nn.functional.dropout(prob, p=dropout, training=module.training)
    return torch.matmul(prob, v).transpose(1, 2).contiguous(), prob


def set_sink_attention(model, enabled):
    name = "inkling_packed_sink_eager"
    if enabled:
        inkling.ALL_ATTENTION_FUNCTIONS.register(name, sink_attention)
    for module in model.modules():
        if isinstance(
            module,
            (inkling.Inkling2LoopSlidingAttention, inkling.Inkling2LoopFullAttention),
        ):
            if enabled and not hasattr(module, "_sink_config"):
                module._sink_config = module.config
                module.config = copy(module.config)
                module.config._attn_implementation = name
            elif not enabled and hasattr(module, "_sink_config"):
                module.config = module._sink_config
                del module._sink_config
    model.fused_sink = enabled

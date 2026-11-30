"""Pack learned sink logits and their gradients around ATen's FP32 softmax."""

import ctypes
from copy import copy
from functools import cache
from pathlib import Path

import torch
import triton
import triton.language as tl
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers.models.inkling2_loop import modeling_inkling2_loop as inkling

from inkling_relative import DeferredRelativeBias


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


@triton.jit
def _ordered_sink_dx(Dy, P, Ds, Db, Dk, K: tl.constexpr, Scale: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    lane = tl.arange(0, 32)
    total = tl.full((32,), 0, tl.float32)
    for step in tl.static_range((K + 32) // 32):
        i = step * 32 + lane
        p = tl.load(P + row * (K + 1) + i, i <= K, 0)
        dy = tl.load(Dy + row * K + i, i < K, 0).to(tl.float32)
        total += p * dy
    for shift in tl.static_range(5):
        other = tl.inline_asm_elementwise(
            asm="shfl.sync.bfly.b32 $0, $1, $2, 31, -1;",
            constraints="=f,f,r",
            args=[total, 16 >> shift],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )
        total += other
    for step in tl.static_range((K + 32) // 32):
        i = step * 32 + lane
        p = tl.load(P + row * (K + 1) + i, i <= K, 0)
        dy = tl.load(Dy + row * K + i, i < K, 0).to(tl.float32)
        dlogit = tl.fma(-p, total, p * dy).to(tl.bfloat16)
        tl.store(Db + row * K + i, dlogit, i < K)
        tl.store(Ds + row * K + i, dlogit.to(tl.float32) * Scale, i < K)
        tl.store(Dk + row + (i - K), dlogit, i == K)


class _Strides(ctypes.Structure):
    _fields_ = [(k, ctypes.c_int64) for k in ("batch", "head", "query", "key")]


@cache
def row_kernel(relative=False):
    lib = ctypes.CDLL(str(Path(__file__).parent / "build/libinkling_sink_rows.so"))
    fn = lib.inkling_relative_sink_rows if relative else lib.inkling_sink_rows
    fn.argtypes = (
        [ctypes.c_void_p] * 10
        + [ctypes.c_int] * 3
        + [ctypes.c_float]
        + [_Strides] * 4
        + [ctypes.c_int, ctypes.c_int]
        + ([ctypes.c_void_p, ctypes.c_int64] if relative else [])
        + [ctypes.c_void_p]
    )
    fn.restype = ctypes.c_int
    return fn


def run_rows(
    scores, bias, mask, sinks, dy, pre, stats, out, db, dk, scale, distance=None
):
    n, h, q, k = pre.shape
    if (
        k != 512
        or pre.dtype != torch.bfloat16
        or not pre.is_cuda
        or not pre.is_contiguous()
    ):
        raise ValueError("expected contiguous 512-key CUDA BF16 rows")
    tensors = (scores, bias, mask, sinks, dy, pre, stats, out, db, dk)
    if any(t.device != pre.device for t in tensors if t is not None):
        raise ValueError("attention rows must be on the same device")
    with torch.cuda.device(pre.device):
        stream = torch.cuda.current_stream()
        relative = distance is not None
        if relative and (
            distance.shape != (q, k)
            or distance.device != pre.device
            or distance.dtype != torch.long
        ):
            raise ValueError("expected CUDA int64 query-key distances")
        rc = row_kernel(relative)(
            *(t.data_ptr() if t is not None else None for t in tensors),
            n * h * q,
            h,
            q,
            scale,
            *(
                _Strides(*t.stride()) if t is not None else _Strides()
                for t in (db if relative and dy is not None else bias, mask, sinks, dy)
            ),
            mask is not None and mask.dtype == torch.bfloat16,
            dy is not None,
            *((distance.data_ptr(), distance.stride(0)) if relative else ()),
            stream.cuda_stream,
        )
        if rc:
            raise RuntimeError(f"compact attention softmax returned CUDA status {rc}")
        for t in (*tensors, distance):
            if t is not None:
                t.record_stream(stream)


class CompactSinkSoftmax(torch.autograd.Function):
    """Save pre-mask BF16 scores and three FP32 row statistics for the exact derivative."""

    @staticmethod
    def forward(ctx, scores, bias, mask, sinks, scale, distance=None):
        if (
            scores.ndim != 4
            or scores.size(-1) != 512
            or scores.dtype != torch.bfloat16
            or bias.shape != scores.shape
            or bias.dtype != scores.dtype
            or sinks.shape != (*scores.shape[:-1], 1)
            or sinks.dtype != scores.dtype
            or (
                mask is not None
                and (
                    mask.dtype not in (torch.bfloat16, torch.float32)
                    or mask.requires_grad
                )
            )
        ):
            raise ValueError("unsupported compact sink operands")
        scores = scores.contiguous()
        mask = mask.expand_as(scores) if mask is not None else None
        pre = torch.empty_like(scores)
        stats = scores.new_empty((*scores.shape[:-1], 3), dtype=torch.float32)
        out = torch.empty_like(scores)
        run_rows(
            scores,
            bias,
            mask,
            sinks,
            None,
            pre,
            stats,
            out,
            None,
            None,
            scale,
            distance,
        )
        ctx.save_for_backward(pre, stats, mask, distance)
        ctx.scale = scale
        return out

    @staticmethod
    def backward(ctx, dy):
        pre, stats, mask, distance = ctx.saved_tensors
        ds = torch.empty_like(pre)
        if distance is None:
            db = torch.empty_like(pre)
        else:
            b, h, q, k = pre.shape
            db = pre.new_empty((b, q, h, k)).transpose(1, 2)
        dk = pre.new_empty((*pre.shape[:-1], 1))
        run_rows(
            None, None, mask, None, dy, pre, stats, ds, db, dk, ctx.scale, distance
        )
        return (ds, db, None, dk, None, None)[: len(ctx.needs_input_grad)]


class SinkSoftmax(torch.autograd.Function):
    @staticmethod
    def forward(ctx, scores, bias, mask, sinks, scale, ordered=False):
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
        ctx.ordered = ordered and 32 <= k + 1 <= 1024
        return prob[..., :-1].to(scores.dtype)

    @staticmethod
    def backward(ctx, dy):
        (prob,) = ctx.saved_tensors
        k = dy.size(-1)
        grid = (dy.numel() // k,)
        block = triton.next_power_of_2(k)
        with torch.cuda.device(dy.device):
            ds = torch.empty_like(dy, memory_format=torch.contiguous_format)
            db = torch.empty_like(ds)
            dk = dy.new_empty((*dy.shape[:-1], 1))
            if ctx.ordered:
                _ordered_sink_dx[grid](
                    dy.contiguous(),
                    prob,
                    ds,
                    db,
                    dk,
                    k,
                    ctx.scale,
                    num_warps=1,
                    enable_fp_fusion=False,
                )
                return (ds, db, None, dk, None, None)[: len(ctx.needs_input_grad)]
            grad = torch.empty_like(prob)
            _pad_gradient[grid](dy.contiguous(), grad, k, block)
            dlogits = torch.ops.aten._softmax_backward_data(
                grad, prob, -1, torch.float32
            )
            _split_gradient[grid](
                dlogits, ds, db, dk, k, ctx.scale, block, enable_fp_fusion=False
            )
        return (ds, db, None, dk, None, None)[: len(ctx.needs_input_grad)]


def sdpa_with_sink(module, query, key, value, mask, bias, sink, scale, backend):
    # A zero key/value contributes the learned logit only to the denominator.
    # The remaining padded columns meet the efficient backend's stride alignment.
    pad = 8 - key.size(-2) % 8
    keys, values = (
        F.pad(inkling.repeat_kv(t, module.num_key_value_groups), (0, 0, 0, pad))
        for t in (key, value)
    )
    bias = bias if mask is None else bias + mask
    bias = F.pad(torch.cat((bias, sink), -1), (0, pad - 1), value=-float("inf"))
    with sdpa_kernel(backend):
        out = F.scaled_dot_product_attention(
            query, keys, values, bias, dropout_p=0.0, scale=scale
        )
    return out.transpose(1, 2).contiguous()


def grouped_head_product(left, shared, transposed):
    batch, heads, queries, width = left.shape
    kv_heads = shared.size(1)
    a = left.reshape(batch * kv_heads, heads // kv_heads * queries, width)
    b = shared.flatten(0, 1)
    out = torch.bmm(a, b.mT if transposed else b)
    return out.reshape(batch, heads, queries, out.size(-1))


class PerHeadGradient(torch.autograd.Function):
    """Share K/V reads while retaining the per-query-head BF16 weight gradients."""

    @staticmethod
    def forward(ctx, left, shared, transposed):
        ctx.save_for_backward(left, shared)
        ctx.transposed = transposed
        return grouped_head_product(left, shared, transposed)

    @staticmethod
    def backward(ctx, dy):
        left, shared = ctx.saved_tensors
        dl = grouped_head_product(dy, shared, not ctx.transposed)
        per_head = (
            torch.matmul(dy.mT, left) if ctx.transposed else torch.matmul(left.mT, dy)
        )
        ds = per_head.reshape(
            shared.shape[0], shared.shape[1], -1, *shared.shape[-2:]
        ).sum(2)
        return dl, ds, None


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
    deferred = (
        position_bias if isinstance(position_bias, DeferredRelativeBias) else None
    )
    if deferred is not None:
        position_bias = deferred.logits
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
        if deferred is not None:
            position_bias = deferred.materialize()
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
    if (
        getattr(module, "_sink_efficient", False)
        and module.training
        and torch.is_grad_enabled()
        and dropout == 0
        and isinstance(module, inkling.Inkling2LoopSlidingAttention)
        and query.shape[-2:] == (512, 128)
        and key.size(-2) == 512
        and not kwargs.get("output_attentions", False)
        and not getattr(module.config, "output_attentions", False)
    ):
        return sdpa_with_sink(
            module,
            query,
            key,
            value,
            attention_mask,
            position_bias,
            sinks,
            scaling,
            SDPBackend.EFFICIENT_ATTENTION,
        ), None
    shared_kv = (
        getattr(module, "_sink_shared_kv", False)
        and module.training
        and torch.is_grad_enabled()
        and isinstance(module, inkling.Inkling2LoopSlidingAttention)
        and query.shape[1:] == (24, 512, 128)
        and key.shape[1:] == (8, 512, 128)
        and value.shape == key.shape
    )
    if shared_kv:
        scores = PerHeadGradient.apply(query, key, True)
    else:
        k = inkling.repeat_kv(key, module.num_key_value_groups)
        scores = torch.matmul(query, k.transpose(2, 3))
    if (
        getattr(module, "_sink_compact", False)
        and module.training
        and torch.is_grad_enabled()
        and scores.size(-1) == 512
    ):
        prob = CompactSinkSoftmax.apply(
            scores,
            position_bias,
            attention_mask,
            sinks,
            scaling,
            deferred.distance if deferred is not None else None,
        )
    else:
        if deferred is not None:
            position_bias = deferred.materialize()
        prob = SinkSoftmax.apply(
            scores,
            position_bias,
            attention_mask,
            sinks,
            scaling,
            getattr(module, "_sink_ordered", False),
        )
    prob = torch.nn.functional.dropout(prob, p=dropout, training=module.training)
    if shared_kv:
        context = PerHeadGradient.apply(prob, value, False)
    else:
        v = inkling.repeat_kv(value, module.num_key_value_groups)
        context = torch.matmul(prob, v)
    return context.transpose(1, 2).contiguous(), prob


def set_sink_attention(model, enabled):
    name = "inkling_packed_sink_eager"
    if enabled:
        inkling.ALL_ATTENTION_FUNCTIONS.register(name, sink_attention)
    for module in model.modules():
        if isinstance(
            module,
            (inkling.Inkling2LoopSlidingAttention, inkling.Inkling2LoopFullAttention),
        ):
            module._sink_efficient = enabled == "efficient"
            module._sink_ordered = enabled in (
                "ordered",
                "ordered-kv",
                "compact-kv",
                "relative-kv",
            )
            module._sink_shared_kv = enabled in (
                "ordered-kv",
                "compact-kv",
                "relative-kv",
            )
            module._sink_compact = enabled in ("compact-kv", "relative-kv")
            module.relative_position_bias._defer_sink_bias = enabled == "relative-kv"
            if enabled and not hasattr(module, "_sink_config"):
                module._sink_config = module.config
                module.config = copy(module.config)
                module.config._attn_implementation = name
            elif not enabled and hasattr(module, "_sink_config"):
                module.config = module._sink_config
                del module._sink_config
    model.fused_sink = enabled

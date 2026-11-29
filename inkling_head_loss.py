"""Sum-reduced causal LM loss for Inkling's frozen softcapped vocabulary head."""

from functools import lru_cache

import torch
import triton
import triton.language as tl
from torch.nn import functional as F
from triton.language.extra.cuda import libdevice


@triton.jit
def _head_dx(
    LogProb,
    Tanh,
    Raw,
    LUT,
    Max,
    LogSum,
    Labels,
    Grad,
    Dx,
    Vocab: tl.constexpr,
    Cap: tl.constexpr,
    Compact: tl.constexpr,
    StrideR: tl.constexpr,
    StrideC: tl.constexpr,
    Block: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * Block + tl.arange(0, Block)
    pos = row.to(tl.int64) * Vocab + col
    valid = col < Vocab
    label = tl.load(Labels + row)
    upstream = tl.where(label != -100, tl.load(Grad), 0.0)
    if Compact:
        raw = tl.load(Raw + row.to(tl.int64) * StrideR + col * StrideC, valid, 0)
        bits = raw.to(tl.uint16, bitcast=True).to(tl.int32)
        score = tl.load(LUT + bits)
        derivative = tl.load(LUT + 65536 + bits)
        logp = (score - tl.load(Max + row)) - tl.load(LogSum + row)
    else:
        logp = tl.load(LogProb + pos, valid, 0.0)
        t = tl.load(Tanh + pos, valid, 0.0)
        derivative = tl.fma(-t, t, 1.0)
    # NLL's one nonzero upstream entry also gives the log-softmax row sum.
    row_sum = -upstream
    direct = tl.where(col == label, row_sum, 0.0)
    dlogit = tl.fma(-libdevice.exp(logp), row_sum, direct)
    dt = dlogit * Cap
    dx = dt * derivative * (1.0 / Cap)
    tl.store(Dx + pos, dx, valid)


class SoftcappedLoss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, labels, cap):
        t = (logits.float() / cap).tanh().contiguous()
        logp = F.log_softmax(t * cap, dim=-1)
        labels = labels.contiguous()
        loss = F.nll_loss(logp, labels, reduction="sum")
        ctx.save_for_backward(logp, t, labels)
        ctx.dtype = logits.dtype
        ctx.cap = cap
        return loss

    @staticmethod
    def backward(ctx, grad):
        logp, t, labels = ctx.saved_tensors
        rows, vocab = logp.shape
        dx = torch.empty_like(logp, dtype=ctx.dtype)
        with torch.cuda.device(logp.device):
            _head_dx[(rows, triton.cdiv(vocab, 256))](
                logp,
                t,
                None,
                None,
                None,
                None,
                labels,
                grad,
                dx,
                vocab,
                ctx.cap,
                False,
                0,
                0,
                256,
                enable_fp_fusion=False,
            )
        return dx, None, None


@lru_cache(maxsize=8)
def head_table(device, cap):
    with torch.cuda.device(device), torch.inference_mode(False), torch.no_grad():
        values = (
            torch.arange(65536, device=device, dtype=torch.int32)
            .short()
            .view(torch.bfloat16)
            .float()
        )
        t = (values / cap).tanh()
        derivative = torch.ops.aten.tanh_backward(torch.ones_like(t), t)
        table = torch.cat((t * cap, derivative))
        stream = torch.cuda.current_stream()
        return table, stream, stream.record_event()


@triton.jit
def _capped_scores(
    X, Lut, Y, Vocab: tl.constexpr, R: tl.constexpr, C: tl.constexpr, B: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * B + tl.arange(0, B)
    raw = tl.load(X + row * R + col * C, col < Vocab, 0)
    bits = raw.to(tl.uint16, bitcast=True).to(tl.int32)
    tl.store(Y + row * Vocab + col, tl.load(Lut + bits), col < Vocab)


class CompactSoftcappedLoss(torch.autograd.Function):
    """Save BF16 head outputs and two row statistics for the log-softmax derivative."""

    @staticmethod
    def forward(ctx, logits, labels, cap):
        rows, vocab = logits.shape
        if not logits.is_cuda or logits.dtype != torch.bfloat16:
            raise ValueError("compact head loss requires BF16 CUDA logits")
        table, producer, ready = head_table(logits.device, cap)
        scores = torch.empty((rows, vocab), device=logits.device, dtype=torch.float32)
        with torch.cuda.device(logits.device):
            stream = torch.cuda.current_stream()
            if stream != producer:
                stream.wait_event(ready)
                table.record_stream(stream)
            _capped_scores[(rows, triton.cdiv(vocab, 256))](
                logits, table, scores, vocab, *logits.stride(), 256
            )
        logp = F.log_softmax(scores, dim=-1)
        maxima, indices = scores.max(-1)
        logsum = -logp.gather(1, indices[:, None]).flatten()
        labels = labels.contiguous()
        ctx.save_for_backward(logits, table, maxima, logsum, labels)
        ctx.cap = cap
        return F.nll_loss(logp, labels, reduction="sum")

    @staticmethod
    def backward(ctx, grad):
        raw, table, maxima, logsum, labels = ctx.saved_tensors
        rows, vocab = raw.shape
        dx = torch.empty((rows, vocab), device=raw.device, dtype=raw.dtype)
        with torch.cuda.device(raw.device):
            _head_dx[(rows, triton.cdiv(vocab, 256))](
                None,
                None,
                raw,
                table,
                maxima,
                logsum,
                labels,
                grad,
                dx,
                vocab,
                ctx.cap,
                True,
                *raw.stride(),
                256,
                enable_fp_fusion=False,
            )
        return dx, None, None

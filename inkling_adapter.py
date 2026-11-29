"""BF16 grouped LoRA for sorted expert assignments. Weight gradients use no atomics."""

import torch
import triton
import triton.language as tl


@triton.jit
def _rows(
    X,
    W,
    Ends,
    Y,
    K: tl.constexpr,
    N: tl.constexpr,
    E: tl.constexpr,
    SE: tl.constexpr,
    SN: tl.constexpr,
    SK: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    EE: tl.constexpr,
):
    tile = tl.program_id(0)
    # Each segment has room for its last partial tile. Empty segments cost at
    # most one empty tile. The launch size is independent of routing skew.
    ids = tl.arange(0, EE)
    stops = tl.load(Ends + ids, ids < E, other=0)
    expert = tl.sum(((ids < E) & (tile >= stops // BM + ids + 1)).to(tl.int32), 0)
    if expert < E:
        start = tl.load(Ends + expert - 1, expert > 0, other=0)
        stop = tl.load(Ends + expert)
        first = start + (tile - start // BM - expert) * BM
        if first < stop:
            m = first + tl.arange(0, BM)
            n = tl.program_id(1) * BN + tl.arange(0, BN)
            k = tl.arange(0, BK)
            acc = tl.full((BM, BN), 0, tl.float32)
            for j in range(triton.cdiv(K, BK)):
                col = j * BK + k
                a = tl.load(
                    X + m[:, None] * K + col[None, :],
                    (m[:, None] < stop) & (col[None, :] < K),
                    0,
                )
                b = tl.load(
                    W + expert * SE + col[:, None] * SK + n[None, :] * SN,
                    (col[:, None] < K) & (n[None, :] < N),
                    0,
                )
                acc = tl.dot(a, b, acc)
            tl.store(
                Y + m[:, None] * N + n[None, :],
                acc,
                (m[:, None] < stop) & (n[None, :] < N),
            )


@triton.jit
def _weight(
    X,
    D,
    Ends,
    DW,
    K: tl.constexpr,
    N: tl.constexpr,
    BK: tl.constexpr,
    BN: tl.constexpr,
    BM: tl.constexpr,
):
    expert = tl.program_id(0)
    start = tl.load(Ends + expert - 1, expert > 0, other=0)
    stop = tl.load(Ends + expert)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    k = tl.program_id(2) * BK + tl.arange(0, BK)
    m = tl.arange(0, BM)
    acc = tl.full((BN, BK), 0, tl.float32)
    for j in range(tl.cdiv(stop - start, BM)):
        row = start + j * BM + m
        dy = tl.load(
            D + row[None, :] * N + n[:, None],
            (n[:, None] < N) & (row[None, :] < stop),
            0,
        )
        x = tl.load(
            X + row[:, None] * K + k[None, :],
            (row[:, None] < stop) & (k[None, :] < K),
            0,
        )
        acc = tl.dot(dy, x, acc)
    tl.store(
        DW + (expert * N + n[:, None]) * K + k[None, :],
        acc,
        (n[:, None] < N) & (k[None, :] < K),
    )


def row_product(x, weight, ends):
    e, n, k = weight.shape
    bm, bn, bk = (
        32,
        min(triton.next_power_of_2(n), 64),
        min(triton.next_power_of_2(k), 64),
    )
    out = x.new_empty((x.shape[0], n))
    grid = (x.shape[0] // bm + e, triton.cdiv(n, bn))
    _rows[grid](
        x,
        weight,
        ends,
        out,
        k,
        n,
        e,
        *weight.stride(),
        bm,
        bn,
        bk,
        triton.next_power_of_2(e),
    )
    return out


class SegmentedLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, ends):
        if (
            x.dtype != torch.bfloat16
            or weight.dtype != x.dtype
            or x.ndim != 2
            or weight.ndim != 3
            or x.shape[1] != weight.shape[2]
            or min(weight.shape[1:]) != 16
            or any(d % 16 for d in weight.shape[1:])
            or not weight.is_contiguous()
            or not x.is_contiguous()
            or ends.shape != (weight.shape[0],)
            or not ends.is_contiguous()
            or ends.dtype != torch.int32
            or not x.is_cuda
            or ends.device != x.device
            or weight.device != x.device
        ):
            raise ValueError(
                "expected contiguous BF16 rank-16 expert operands and int32 offsets"
            )
        ctx.save_for_backward(x, weight, ends)
        return row_product(x, weight, ends)

    @staticmethod
    def backward(ctx, dy):
        x, weight, ends = ctx.saved_tensors
        e, n, k = weight.shape
        dy = dy.contiguous()
        dx = (
            row_product(dy, weight.transpose(1, 2), ends)
            if ctx.needs_input_grad[0]
            else None
        )
        dw = None
        if ctx.needs_input_grad[1]:
            dw = torch.empty_like(weight)
            bn, bk = (
                min(triton.next_power_of_2(n), 64),
                min(triton.next_power_of_2(k), 64),
            )
            grid = (e, triton.cdiv(n, bn), triton.cdiv(k, bk))
            _weight[grid](x, dy, ends, dw, k, n, bk, bn, 32)
        return dx, dw, None

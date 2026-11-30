"""Combine routed BF16 assignments without materializing an FP32 [T, top_k, H] tensor."""

import ctypes
from functools import cache
from pathlib import Path

import torch
import triton
import triton.language as tl


@triton.jit
def _weighted(V, Restore, W, token, route: tl.constexpr, col, h: tl.constexpr):
    row = tl.load(Restore + token * 8 + route)
    v = tl.load(V + row * h + col, col < h, other=0).to(tl.float32)
    w = tl.load(W + token * 8 + route).to(tl.float32)
    return tl.inline_asm_elementwise(
        "mul.rn.f32 $0, $1, $2;", "=f,f,f", [v, w], tl.float32, is_pure=True, pack=1
    )


@triton.jit
def _add_rn(a, b):
    return tl.inline_asm_elementwise(
        "add.rn.f32 $0, $1, $2;", "=f,f,f", [a, b], tl.float32, is_pure=True, pack=1
    )


@triton.jit
def _gather_input(
    X,
    Order,
    Out,
    H: tl.constexpr,
    RowStride: tl.constexpr,
    ColStride: tl.constexpr,
    Block: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * Block + tl.arange(0, Block)
    token = tl.load(Order + row) // 8
    val = tl.load(X + token * RowStride + col * ColStride, col < H, 0)
    tl.store(Out + row * H + col, val, col < H)


@triton.jit
def _gather_packed(
    X,
    Order,
    Codes,
    Scales,
    Gains,
    Out,
    Q,
    S,
    G,
    H: tl.constexpr,
    XS: tl.constexpr,
    Block: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    part = tl.program_id(1)
    token = tl.load(Order + row) // 8
    col = part * Block + tl.arange(0, Block)
    qcol = part * (Block // 2) + tl.arange(0, Block // 2)
    scol = part * (Block // 16) + tl.arange(0, Block // 16)
    values = tl.load(X + token * XS[0] + col * XS[1], col < H, 0)
    tl.store(Out + row * H + col, values, col < H)
    tl.store(
        Q + row * (H // 2) + qcol,
        tl.load(Codes + token * (H // 2) + qcol, qcol < H // 2, 0),
        qcol < H // 2,
    )
    tl.store(
        S + row * (H // 16) + scol,
        tl.load(Scales + token * (H // 16) + scol, scol < H // 16, 0),
        scol < H // 16,
    )
    if part == 0:
        tl.store(G + row, tl.load(Gains + token))


@triton.jit
def _gather_input_dx(
    Dy, Sorted, Dx, H: tl.constexpr, Block: tl.constexpr, Bf16: tl.constexpr
):
    token = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * Block + tl.arange(0, Block)
    total = tl.full((Block,), 0.0, tl.float32)
    for route in tl.static_range(8):
        idx = tl.load(Sorted + token * 8 + route)
        dy = tl.load(Dy + idx * H + col, col < H, 0).to(tl.float32)
        total = _add_rn(total, dy)
        if Bf16:
            total = total.to(tl.bfloat16).to(tl.float32)
    tl.store(Dx + token * H + col, total, col < H)


class GatherInput(torch.autograd.Function):
    """Gather active BF16 projection inputs and reduce eight gradients in sorted assignment order."""

    @staticmethod
    def forward(ctx, x, order, restore, pack=False):
        rows = x.size(0)
        if (
            not x.is_cuda
            or x.dtype not in (torch.float32, torch.bfloat16)
            or order.shape != (rows * 8,)
            or restore.shape != order.shape
            or any(
                t.device != x.device or t.dtype != torch.long or not t.is_contiguous()
                for t in (order, restore)
            )
        ):
            raise ValueError(
                "expected colocated token rows and two contiguous eight-way routing permutations"
            )
        h = x.size(1)
        out = x.new_empty((rows * 8, h), dtype=torch.bfloat16)
        with torch.cuda.device(x.device):
            if pack:
                from inkling_weights import token_operands

                (codes, scales, _), gains = token_operands(x.unsqueeze(0))
                q = codes.new_empty((1, rows * 8, h // 2))
                s = scales.new_empty((1, rows * 8, h // 16))
                g = gains.new_empty((1, rows * 8, 1))
                _gather_packed[(rows * 8, triton.cdiv(h, 512))](
                    x, order, codes, scales, gains, out, q, s, g, h, x.stride(), 512
                )
                ctx.save_for_backward(restore)
                ctx.dtype = x.dtype
                ctx.mark_non_differentiable(q, s, g)
                ctx.set_materialize_grads(False)
                return out, q, s, g
            _gather_input[(rows * 8, triton.cdiv(h, 512))](
                x, order, out, h, *x.stride(), 512
            )
        ctx.save_for_backward(restore)
        ctx.dtype = x.dtype
        return out

    @staticmethod
    def backward(ctx, dy, *unused):
        (restore,) = ctx.saved_tensors
        rows = restore.numel() // 8
        h = dy.size(1)
        with torch.cuda.device(dy.device):
            ordered = restore.view(rows, 8).sort(1).values
            dx = dy.new_empty((rows, h), dtype=ctx.dtype)
            _gather_input_dx[(rows, triton.cdiv(h, 256))](
                dy.contiguous(), ordered, dx, h, 256, ctx.dtype == torch.bfloat16
            )
        return (dx, None, None, None)[: len(ctx.needs_input_grad)]


@triton.jit
def _combine_eight(V, Restore, W, Out, H: tl.constexpr, B: tl.constexpr):
    token = tl.program_id(0)
    col = tl.program_id(1) * B + tl.arange(0, B)
    # Match ATen's four accumulators for a contiguous [tokens, 8, hidden] sum(1).
    result = tl.full((B,), 0, tl.float32)
    for j in tl.static_range(4):
        first = _weighted(V, Restore, W, token, j, col, H)
        second = _weighted(V, Restore, W, token, j + 4, col, H)
        result = _add_rn(result, _add_rn(first, second))
    tl.store(Out + token * H + col, result, col < H)


@triton.jit
def _combine_grad_parts(V, Restore, W, Dy, Dv, Parts, H: tl.constexpr, B: tl.constexpr):
    assignment = tl.program_id(0)
    col = tl.program_id(1) * B + tl.arange(0, B)
    row = tl.load(Restore + assignment)
    g = tl.load(Dy + (assignment // 8) * H + col, col < H, other=0).to(tl.float32)
    val = tl.load(V + row * H + col, col < H, other=0).to(tl.float32)
    gain = tl.load(W + assignment).to(tl.float32)
    tl.store(Dv + row * H + col, g * gain, col < H)
    tl.store(Parts + assignment * H + col, g * val, col < H)


@cache
def route_grad_kernel():
    fn = ctypes.CDLL(
        str(Path(__file__).parent / "build/libinkling_route_grad.so")
    ).inkling_route_grad
    fn.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
    fn.restype = ctypes.c_int
    return fn


class OrderedCombine(torch.autograd.Function):
    """Read sorted expert outputs directly and retain ATen's routing gradient reduction."""

    @staticmethod
    def forward(ctx, values, restore, weights, output_dtype, direct=False):
        ctx.direct = direct
        n, top = weights.shape
        h = values.size(1)
        if (
            top != 8
            or not n
            or not h
            or values.shape[0] != n * top
            or restore.shape != (n * top,)
        ):
            raise ValueError("expected eight sorted assignments per token")
        if (
            not values.is_cuda
            or values.dtype != torch.bfloat16
            or restore.dtype != torch.long
            or weights.dtype not in (torch.float32, torch.bfloat16)
            or values.device != weights.device
            or values.device != restore.device
        ):
            raise ValueError(
                "expected colocated CUDA BF16 outputs, routing weights and int64 inverse permutation"
            )
        values, restore, weights = (
            values.contiguous(),
            restore.contiguous(),
            weights.contiguous(),
        )
        out = values.new_empty((n, h), dtype=output_dtype)
        with torch.cuda.device(values.device):
            _combine_eight[(n, triton.cdiv(h, 128))](
                values, restore, weights, out, h, 128, enable_fp_fusion=False
            )
        ctx.save_for_backward(values, restore, weights)
        return out

    @staticmethod
    def backward(ctx, dy):
        values, restore, weights = ctx.saved_tensors
        rows, h = values.shape
        dv = torch.empty_like(values)
        if (
            ctx.direct
            and h == 2304
            and rows >= 16
            and dy.dtype in (torch.bfloat16, torch.float32)
        ):
            dw = torch.empty_like(weights)
            with torch.cuda.device(values.device):
                stream = torch.cuda.current_stream()
                buffers = values, restore, weights, dy.contiguous(), dv, dw
                rc = route_grad_kernel()(
                    *(x.data_ptr() for x in buffers),
                    rows,
                    dy.dtype == torch.bfloat16,
                    weights.dtype == torch.bfloat16,
                    stream.cuda_stream,
                )
                if rc:
                    raise RuntimeError(
                        f"ordered route gradient returned CUDA status {rc}"
                    )
                for x in buffers:
                    x.record_stream(stream)
            return (dv, None, dw, None, None)[: len(ctx.needs_input_grad)]
        parts = values.new_empty((rows, h), dtype=torch.float32)
        with torch.cuda.device(values.device):
            _combine_grad_parts[(rows, triton.cdiv(h, 128))](
                values,
                restore,
                weights,
                dy.contiguous(),
                dv,
                parts,
                h,
                128,
                enable_fp_fusion=False,
            )
        return (
            dv,
            None,
            parts.sum(-1).reshape_as(weights).to(weights.dtype),
            None,
            None,
        )[: len(ctx.needs_input_grad)]


@triton.jit
def _combine(V, Restore, W, Out, H: tl.constexpr, TOP: tl.constexpr, B: tl.constexpr):
    token = tl.program_id(0)
    col = tl.program_id(1) * B + tl.arange(0, B)
    acc = tl.full((B,), 0, tl.float32)
    for j in tl.static_range(TOP):
        row = tl.load(Restore + token * TOP + j)
        v = tl.load(V + row * H + col, col < H, 0).to(tl.float32)
        gain = tl.load(W + token * TOP + j).to(tl.float32)
        acc += v * gain
    tl.store(Out + token * H + col, acc, col < H)


@triton.jit
def _backward(
    V, Restore, W, Dy, Dv, Dw, H: tl.constexpr, TOP: tl.constexpr, B: tl.constexpr
):
    assignment = tl.program_id(0)
    token = assignment // TOP
    row = tl.load(Restore + assignment)
    col = tl.arange(0, B)
    g = tl.load(Dy + token * H + col, col < H, 0).to(tl.float32)
    w = tl.load(W + assignment).to(tl.float32)
    v = tl.load(V + row * H + col, col < H, 0).to(tl.float32)
    tl.store(Dv + row * H + col, g * w, col < H)
    tl.store(Dw + assignment, tl.sum(g * v, 0))


class Combine(torch.autograd.Function):
    @staticmethod
    def forward(ctx, values, restore, weights, output_dtype):
        n, top = weights.shape
        h = values.shape[1]
        if (
            values.shape[0] != n * top
            or restore.shape != (n * top,)
            or not values.is_contiguous()
            or not restore.is_contiguous()
            or not values.is_cuda
            or weights.device != values.device
            or restore.device != values.device
            or restore.dtype != torch.long
            or values.dtype != torch.bfloat16
            or weights.dtype not in (torch.bfloat16, torch.float32)
        ):
            raise ValueError(
                "expected BF16 sorted assignments, routing weights and an inverse permutation"
            )
        weights = weights.contiguous()
        out = values.new_empty((n, h), dtype=output_dtype)
        _combine[(n, triton.cdiv(h, 256))](
            values, restore, weights, out, h, top, 256, enable_fp_fusion=False
        )
        ctx.save_for_backward(values, restore, weights)
        return out

    @staticmethod
    def backward(ctx, dy):
        values, restore, weights = ctx.saved_tensors
        dv, dw = torch.empty_like(values), torch.empty_like(weights)
        h = values.shape[1]
        _backward[(values.shape[0],)](
            values,
            restore,
            weights,
            dy.contiguous(),
            dv,
            dw,
            h,
            weights.shape[1],
            triton.next_power_of_2(h),
            enable_fp_fusion=False,
        )
        return dv, None, dw, None

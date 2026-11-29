"""Combine routed BF16 assignments without materializing an FP32 [T, top_k, H] tensor."""

import torch
import triton
import triton.language as tl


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

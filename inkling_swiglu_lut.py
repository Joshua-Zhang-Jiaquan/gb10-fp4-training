"""Evaluate Inkling's scalar nonlinearities once for each possible BF16 bit pattern."""

from functools import lru_cache

import torch
import triton
import triton.language as tl


@lru_cache(maxsize=16)
def tables(device, gate_cap, up_cap):
    with torch.cuda.device(device), torch.inference_mode(False), torch.no_grad():
        x = (
            torch.arange(65536, device=device, dtype=torch.int32)
            .short()
            .view(torch.bfloat16)
            .float()
        )
        tg, tu = torch.tanh(x / gate_cap), torch.tanh(x / up_cap)
        g, u, s = tg * gate_cap, tu * up_cap, torch.sigmoid(x)
        ones = torch.ones_like(x)
        buf = torch.stack(
            (
                g * s,
                u,
                g,
                s,
                torch.ops.aten.tanh_backward(ones, tg),
                torch.ops.aten.tanh_backward(ones, tu),
            )
        )
        ready = torch.cuda.Event()
        producer = torch.cuda.current_stream()
        ready.record(producer)
        return buf, ready, producer


@triton.jit
def _lookup(
    x,
    lut,
    dy,
    out,
    size,
    width: tl.constexpr,
    gc: tl.constexpr,
    uc: tl.constexpr,
    backward: tl.constexpr,
    block: tl.constexpr,
):
    i = tl.program_id(0) * block + tl.arange(0, block)
    mask = i < size
    start = i + i // width * width
    gate = tl.load(x + start, mask, other=0).to(tl.uint16, bitcast=True).to(tl.int32)
    up = (
        tl.load(x + start + width, mask, other=0)
        .to(tl.uint16, bitcast=True)
        .to(tl.int32)
    )
    a = tl.load(lut + gate)
    b = tl.load(lut + 65536 + up)
    if backward:
        d = tl.load(dy + i, mask, other=0).to(tl.float32)
        g = tl.load(lut + 2 * 65536 + gate)
        s = tl.load(lut + 3 * 65536 + gate)
        dg = tl.load(lut + 4 * 65536 + gate)
        du = tl.load(lut + 5 * 65536 + up)
        dz = d * b
        from_gate = ((dz * s * gc) * dg) * (1.0 / gc)
        from_sigmoid = ((dz * g) * (1.0 - s)) * s
        tl.store(out + start, from_gate + from_sigmoid, mask)
        tl.store(out + start + width, ((d * a * uc) * du) * (1.0 / uc), mask)
    else:
        tl.store(out + i, a * b, mask)


class LookupSwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gate_cap, up_cap):
        if (
            not x.is_cuda
            or x.dtype != torch.bfloat16
            or not x.ndim
            or not x.numel()
            or x.shape[-1] % 2
        ):
            raise ValueError("expected nonempty CUDA BF16 gate/up pairs")
        x = x.contiguous()
        width = x.shape[-1] // 2
        y = x.new_empty((*x.shape[:-1], width))
        with torch.cuda.device(x.device):
            lut, ready, producer = tables(x.device, gate_cap, up_cap)
            stream = torch.cuda.current_stream()
            if stream != producer:
                stream.wait_event(ready)
            lut.record_stream(stream)
            _lookup[(triton.cdiv(y.numel(), 256),)](
                x,
                lut,
                None,
                y,
                y.numel(),
                width,
                gate_cap,
                up_cap,
                False,
                256,
                enable_fp_fusion=False,
            )
        ctx.save_for_backward(x)
        ctx.caps = (gate_cap, up_cap)
        return y

    @staticmethod
    def backward(ctx, dy):
        return lookup_gradient(ctx, dy, 256)


class ScalarLookupSwiGLU(LookupSwiGLU):
    @staticmethod
    def backward(ctx, dy):
        # SM121 packs adjacent FP32 operations with two values per lane.
        # Near cancellation in the gate derivative, those launches changed BF16 gradients.
        return lookup_gradient(ctx, dy, 128)


def lookup_gradient(ctx, dy, block):
    (x,) = ctx.saved_tensors
    dx = torch.empty_like(x)
    with torch.cuda.device(x.device):
        lut, ready, producer = tables(x.device, *ctx.caps)
        stream = torch.cuda.current_stream()
        if stream != producer:
            stream.wait_event(ready)
        lut.record_stream(stream)
        _lookup[(triton.cdiv(dy.numel(), block),)](
            x,
            lut,
            dy.contiguous(),
            dx,
            dy.numel(),
            dy.shape[-1],
            *ctx.caps,
            True,
            block,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return dx, None, None


class ReplaySwiGLU(LookupSwiGLU):
    """Use lookup forward and replay the original autograd expression for the gradient."""

    @staticmethod
    def backward(ctx, dy):
        (x,) = ctx.saved_tensors
        gc, uc = ctx.caps
        with torch.enable_grad():
            source = x.detach().requires_grad_()
            gate, up = (part.float() for part in source.chunk(2, -1))
            capped_gate = torch.tanh(gate / gc) * gc
            capped_up = torch.tanh(up / uc) * uc
            output = (capped_gate * torch.sigmoid(gate) * capped_up).to(x.dtype)
            (dx,) = torch.autograd.grad(output, source, dy)
        return dx, None, None

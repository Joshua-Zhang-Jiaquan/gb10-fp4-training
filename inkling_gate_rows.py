"""Ordered CUDA reductions for the hidden and message gate states."""

import ctypes
from functools import cache
from pathlib import Path

import torch
import triton
import triton.language as tl


class _GateStrides(ctypes.Structure):
    _fields_ = [(name, ctypes.c_int64) for name in ("batch", "token", "channel")]


@cache
def paired_kernel():
    fn = ctypes.CDLL(
        str(Path(__file__).parent / "build/libinkling_gate_rows.so")
    ).inkling_gate_rows
    fn.argtypes = (
        [ctypes.c_void_p] * 10
        + [ctypes.c_int] * 3
        + [_GateStrides] * 3
        + [ctypes.c_float, ctypes.c_int, ctypes.c_void_p]
    )
    fn.restype = ctypes.c_int
    return fn


def paired_rows(h, m, hi, mi, states, eps, f=None, g=None, dy=None):
    b, t, w = h.shape
    if (
        h.dtype != torch.float32
        or m.dtype != h.dtype
        or not h.is_cuda
        or m.shape != h.shape
        or m.device != h.device
        or w < 128
        or w > 4096
        or w % 128
        or b * t < 16
        or states.dtype not in (torch.bfloat16, torch.float32)
        or states.shape != (b, t, 2 * w)
        or not states.is_contiguous()
        or states.device != h.device
        or any(
            v.shape != (b, t, 1)
            or not v.is_contiguous()
            or v.dtype != h.dtype
            or v.device != h.device
            for v in (hi, mi)
        )
        or (
            dy is not None
            and any(
                v is None
                or v.shape != h.shape
                or v.device != h.device
                or v.dtype != h.dtype
                for v in (dy, f, g)
            )
        )
        or (dy is not None and (not f.is_contiguous() or not g.is_contiguous()))
    ):
        raise ValueError("unsupported paired gate operands")
    dh, dm = (
        (h.new_empty(h.shape), h.new_empty(h.shape)) if dy is not None else (None, None)
    )
    operands = (h, m, hi, mi, states, f, g, dy, dh, dm)
    with torch.cuda.device(h.device):
        stream = torch.cuda.current_stream()
        rc = paired_kernel()(
            *(v.data_ptr() if v is not None else None for v in operands),
            b * t,
            t,
            w,
            _GateStrides(*h.stride()),
            _GateStrides(*m.stride()),
            _GateStrides(*dy.stride()) if dy is not None else _GateStrides(),
            eps,
            states.dtype == torch.bfloat16,
            stream.cuda_stream,
        )
        if rc:
            raise RuntimeError(f"paired gate rows returned CUDA status {rc}")
        for v in operands:
            if v is not None:
                v.record_stream(stream)
    return dh, dm


@cache
def inverse_kernel():
    fn = ctypes.CDLL(
        str(Path(__file__).parent / "build/libinkling_gate_rows.so")
    ).inkling_gate_inverse
    fn.argtypes = (
        [ctypes.c_void_p] * 2
        + [ctypes.c_int] * 3
        + [ctypes.c_int64] * 3
        + [ctypes.c_float, ctypes.c_void_p]
    )
    fn.restype = ctypes.c_int
    return fn


@triton.jit
def _inverse_dx(
    X,
    Inv,
    Di,
    Dx,
    T: tl.constexpr,
    W: tl.constexpr,
    S: tl.constexpr,
    DS: tl.constexpr,
    Block: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * Block + tl.arange(0, Block)
    b, t = row // T, row % T
    x = tl.load(X + b * S[0] + t * S[1] + col * S[2], col < W, 0)
    inv = tl.load(Inv + row)
    di = tl.load(Di + b * DS[0] + t * DS[1])
    cube = (inv * inv) * inv
    corr = ((-0.5 * di) * cube) * (1.0 / W)
    tl.store(Dx + row * W + col, (2.0 * x) * corr, col < W)


class GateInverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, eps, prepared=None):
        if (
            not x.is_cuda
            or x.dtype != torch.float32
            or x.ndim != 3
            or x.stride(-1) != 1
            or x.shape[0] * x.shape[1] < 16
            or not 128 <= x.size(-1) <= 4096
            or x.size(-1) % 128
        ):
            raise ValueError(
                "expected FP32 CUDA gate rows with a contiguous channel dimension"
            )
        if prepared is not None:
            if (
                prepared.device != x.device
                or prepared.dtype != x.dtype
                or prepared.shape != (*x.shape[:-1], 1)
                or not prepared.is_contiguous()
            ):
                raise ValueError("invalid precomputed gate inverses")
            ctx.save_for_backward(x, prepared)
            return prepared
        b, t, w = x.shape
        inv = x.new_empty((b, t, 1))
        with torch.cuda.device(x.device):
            stream = torch.cuda.current_stream()
            rc = inverse_kernel()(
                x.data_ptr(),
                inv.data_ptr(),
                b * t,
                t,
                w,
                *x.stride(),
                eps,
                stream.cuda_stream,
            )
            if rc:
                raise RuntimeError(f"gate inverse returned CUDA status {rc}")
            x.record_stream(stream)
        ctx.save_for_backward(x, inv)
        return inv

    @staticmethod
    def backward(ctx, di):
        x, inv = ctx.saved_tensors
        b, t, w = x.shape
        dx = x.new_empty(x.shape)
        with torch.cuda.device(x.device):
            _inverse_dx[(b * t, triton.cdiv(w, 256))](
                x,
                inv,
                di,
                dx,
                t,
                w,
                x.stride(),
                di.stride(),
                256,
                enable_fp_fusion=False,
            )
        return (dx, None, None)[: len(ctx.needs_input_grad)]

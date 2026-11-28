"""Packed E2M1 GEMMs on SM121; each batch entry is an independent expert."""

import ctypes
import os
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

import torch

_launch = ctypes.CDLL(str(Path(__file__).parent / "build/libnvfp4.so")).launch
_launch.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
_launch.restype = ctypes.c_int
_trace = ContextVar("nvfp4_trace", default=None)
_backend = os.environ.get("NVFP4_BACKEND", "warp")
if _backend in ("cutlass", "hybrid"):
    from cutlass_backend import launch_cutlass
elif _backend != "warp":
    raise ValueError("NVFP4_BACKEND must be warp, cutlass or hybrid")


def current_trace():
    return _trace.get()


@contextmanager
def trace_launches(records=None):
    if records is None:
        records = []
    token = _trace.set(records)
    try:
        yield records
    finally:
        _trace.reset(token)


def gemm(a, b):
    """[E,M,K] @ [E,N,K].T over packed (bytes, scale bytes, global scales)."""
    aq, asc, ag = a
    bq, bsc, bg = b
    e, m, half_k = aq.shape
    n = bq.shape[1]
    k = half_k * 2
    if (
        bq.shape != (e, n, half_k)
        or asc.shape != (e, m, k // 16)
        or bsc.shape != (e, n, k // 16)
    ):
        raise ValueError("incompatible packed shapes")
    if ag.shape != (e,) or bg.shape != (e,):
        raise ValueError("one global scale required per batch entry")
    tensors = (aq, bq, asc, bsc, ag, bg)
    if not all(
        t.is_cuda
        and t.device == aq.device
        and t.is_contiguous()
        and t.data_ptr() % 4 == 0
        for t in tensors
    ):
        raise ValueError("expected aligned contiguous CUDA tensors on one device")
    if any(t.dtype != torch.uint8 for t in tensors[:4]) or any(
        t.dtype != torch.float32 for t in tensors[4:]
    ):
        raise TypeError("expected uint8 payloads and FP32 tensor scales")
    if n % 8 or k % 64:
        raise ValueError("N must be divisible by 8 and K by 64")
    with torch.cuda.device(aq.device):
        out = torch.empty((e, m, n), device=aq.device, dtype=torch.bfloat16)
        stream = torch.cuda.current_stream()
        records = _trace.get()
        if records is not None:
            start, end = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            start.record(stream)
        use_cutlass = _backend == "cutlass" or (
            _backend == "hybrid" and (e > 1 or n >= 4096 or m >= 1024)
        )
        if use_cutlass:
            rc = launch_cutlass(a, b, out, stream)
        else:
            rc = _launch(
                *(t.data_ptr() for t in (*tensors, out)), e, m, n, k, stream.cuda_stream
            )
        if rc:
            raise RuntimeError(f"native launch failed with CUDA status {rc}")
        for t in tensors:
            t.record_stream(stream)
        if records is not None:
            end.record(stream)
            records.append(
                (
                    start,
                    end,
                    dict(
                        kernel="cutlass_sm121a"
                        if use_cutlass
                        else ("grouped_nvfp4_wide" if n % 32 == 0 else "grouped_nvfp4"),
                        experts=e,
                        m=m,
                        n=n,
                        k=k,
                    ),
                )
            )
    return out

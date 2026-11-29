"""BF16 expert contractions using cuBLAS device pointer arrays over active rows."""

import ctypes
from functools import cache

import torch
import triton
import triton.language as tl
from torch.nn import functional as F


@cache
def batched_gemm():
    ptr, integer = ctypes.c_void_p, ctypes.c_int
    cuda_major = torch.version.cuda.split(".", 1)[0]
    lib = ctypes.CDLL(f"libcublas.so.{cuda_major}")
    gemm = lib.cublasGemmBatchedEx
    gemm.argtypes = (
        [ptr]
        + [integer] * 5
        + [ptr, ptr, integer, integer]
        + [ptr, integer, integer]
        + [ptr, ptr]
        + [integer] * 5
    )
    gemm.restype = integer
    mode = lib.cublasGetPointerMode_v2
    mode.argtypes = [ptr, ctypes.POINTER(integer)]
    mode.restype = integer
    return gemm, mode


def launch(ap, bp, cp, ta, tb, m, n, k, lda, ldb, ldc, output_type):
    handle = torch.cuda.current_blas_handle()
    gemm, get_mode = batched_gemm()
    mode = ctypes.c_int()
    if get_mode(handle, ctypes.byref(mode)) or mode.value != 0:
        raise RuntimeError(
            "expert pointer contractions require cuBLAS host alpha/beta mode"
        )
    one, zero = ctypes.c_float(1), ctypes.c_float(0)
    # BF16 inputs (14), FP32 compute (68), default algorithm (-1).
    rc = gemm(
        handle,
        int(ta),
        int(tb),
        m,
        n,
        k,
        ctypes.byref(one),
        ap.data_ptr(),
        14,
        lda,
        bp.data_ptr(),
        14,
        ldb,
        ctypes.byref(zero),
        cp.data_ptr(),
        output_type,
        ldc,
        cp.numel(),
        68,
        -1,
    )
    if rc:
        raise RuntimeError(f"cuBLAS pointer-array GEMM returned status {rc}")


def contract_rows(x, weight, owners, source, tile):
    # x is compact [row,width]. weight is [expert,rank,width] or its strided view.
    width, rank = x.size(1), weight.size(1)
    transposed = weight.stride(2) == 1
    if (
        x.dtype != torch.bfloat16
        or weight.dtype != x.dtype
        or not x.is_contiguous()
        or weight.size(2) != width
        or weight.stride(0) != rank * width
        or weight.stride()[1:] not in ((width, 1), (1, rank))
    ):
        raise ValueError(
            "expected contiguous BF16 rows and densely stored expert matrices"
        )
    source = source.view(-1, tile)
    out = x.new_empty((owners.numel(), tile, rank))
    if not owners.numel():
        return out
    with torch.cuda.device(x.device):
        first = source[:, 0].long().clamp_min_(0)
        rows = x.size(0)
        # Rows past an expert's end have independent outputs and are discarded.
        # Protect the final partial tile from reading beyond the allocation.
        tail_start = max(0, rows - tile)
        tail = F.pad(x[tail_start:], (0, 0, 0, tile - 1))
        row_bytes = width * x.element_size()
        xp = torch.where(
            first + tile <= rows,
            x.data_ptr() + first * row_bytes,
            tail.data_ptr() + (first - tail_start) * row_bytes,
        )
        wp = weight.data_ptr() + owners.long() * (
            weight.stride(0) * weight.element_size()
        )
        yp = out.data_ptr() + torch.arange(owners.numel(), device=x.device) * (
            tile * rank * out.element_size()
        )
        launch(
            wp,
            xp,
            yp,
            transposed,
            False,
            rank,
            tile,
            width,
            width if transposed else rank,
            width,
            rank,
            14,
        )
        stream = torch.cuda.current_stream()
        for tensor in (weight, x, tail, xp, wp, yp, out):
            tensor.record_stream(stream)
        return out.masked_fill_((source < 0)[..., None], 0)


@triton.jit
def _boundary_tiles(
    X,
    Source,
    Bounds,
    Edges,
    Tile: tl.constexpr,
    Width: tl.constexpr,
    Block: tl.constexpr,
):
    expert = tl.program_id(0)
    first = tl.load(Bounds + expert)
    end = tl.load(Bounds + expert + 1)
    if end > first:
        last = (end - 1) * Tile
        if tl.load(Source + last + Tile - 1) < 0:
            i = tl.program_id(1) * Block + tl.arange(0, Block)
            valid = i < Tile * Width
            row = tl.load(Source + last + i // Width, valid, -1)
            value = tl.load(
                X + tl.maximum(row, 0).to(tl.int64) * Width + i % Width,
                valid & (row >= 0),
                0,
            )
            tl.store(Edges + expert.to(tl.int64) * Tile * Width + i, value, valid)


def weight_gradient(wide, narrow, owners, source, bounds, transposed):
    """Compute each 128-row FP32 partial with exact zero padding at expert boundaries."""
    from inkling_tile_epilogue import tile_gradient

    tiles, tile, rank = narrow.shape
    width = wide.size(1)
    shape = (rank, width) if transposed else (width, rank)
    partial = wide.new_empty((tiles, *shape), dtype=torch.float32)
    edges = wide.new_empty((bounds.numel() - 1, tile, width))
    with torch.cuda.device(wide.device):
        _boundary_tiles[(edges.size(0), triton.cdiv(tile * width, 2048))](
            wide, source, bounds, edges, tile, width, 2048
        )
        rows = source.view(tiles, tile)
        row_bytes = width * wide.element_size()
        wp = torch.where(
            rows[:, -1] < 0,
            edges.data_ptr() + owners.long() * (tile * row_bytes),
            wide.data_ptr() + rows[:, 0].long() * row_bytes,
        )
        ids = torch.arange(tiles, device=wide.device)
        nptr = narrow.data_ptr() + ids * (tile * rank * narrow.element_size())
        pp = partial.data_ptr() + ids * (width * rank * partial.element_size())
        if transposed:
            launch(wp, nptr, pp, False, True, width, rank, tile, width, rank, width, 0)
        else:
            launch(nptr, wp, pp, False, True, rank, width, tile, rank, width, rank, 0)
        stream = torch.cuda.current_stream()
        for value in (wide, narrow, edges, wp, nptr, pp, partial):
            value.record_stream(stream)
        return tile_gradient(partial, bounds)

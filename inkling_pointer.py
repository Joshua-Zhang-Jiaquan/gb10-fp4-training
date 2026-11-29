"""BF16 expert contractions using cuBLAS device pointer arrays over active rows."""

import ctypes
from functools import cache
from pathlib import Path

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


@triton.jit
def _tile_ends(Ends, Bounds, E: tl.constexpr, Tile: tl.constexpr, Block: tl.constexpr):
    e = tl.arange(0, Block)
    stop = tl.load(Ends + e, e < E, 0)
    start = tl.load(Ends + e - 1, (e > 0) & (e < E), 0)
    count = (stop - start + Tile - 1) // Tile
    tl.store(Bounds + 1 + e, tl.cumsum(count, axis=0), e < E)
    tl.store(Bounds, 0)


@triton.jit
def _route_tiles(
    Ends,
    Bounds,
    Owners,
    Slots,
    Source,
    E: tl.constexpr,
    Steps: tl.constexpr,
    Tile: tl.constexpr,
):
    tile = tl.program_id(0)
    lo, hi = 0, E
    for _ in tl.static_range(Steps):
        mid = (lo + hi) // 2
        end = tl.load(Bounds + mid + 1, mid < E, 2147483647)
        lo = tl.where(end <= tile, mid + 1, lo)
        hi = tl.where(end <= tile, hi, mid)
    # Extra capacity maps to padding after the last expert.
    owner = tl.minimum(lo, E - 1)
    tl.store(Owners + tile, owner)
    first = tl.load(Ends + owner - 1, owner > 0, 0)
    end = tl.load(Ends + owner)
    row = first + (tile - tl.load(Bounds + owner)) * Tile + tl.arange(0, Tile)
    slot = tile * Tile + tl.arange(0, Tile)
    tl.store(Source + slot, tl.where(row < end, row, -1))
    tl.store(Slots + row, slot, row < end)


def pointer_layout(ends, rows, tile=128, *, fixed_capacity=False):
    """Build both directions of the row map and reusable expert tile boundaries."""
    experts = ends.numel()
    bounds = ends.new_empty(experts + 1)
    with torch.cuda.device(ends.device):
        _tile_ends[(1,)](ends, bounds, experts, tile, triton.next_power_of_2(experts))
        # A trimmed grid requires one scalar read, shared by both projections.
        # Sum of E rounded-up counts is at most ceil(rows/tile) + E - 1.
        if fixed_capacity:
            capacity = triton.cdiv(rows, tile) + experts - 1 if rows else 0
        else:
            capacity = int(bounds[-1])
        owners = ends.new_empty(capacity, dtype=torch.long)
        slots = ends.new_empty(rows, dtype=torch.long)
        source = ends.new_empty(capacity * tile)
        if capacity:
            _route_tiles[(capacity,)](
                ends, bounds, owners, slots, source, experts, experts.bit_length(), tile
            )
    return owners, slots, tile, source, bounds


@triton.jit
def _make_pointers(
    X,
    Edge,
    Other,
    Out,
    Source,
    Owners,
    Ptrs,
    N,
    Rows,
    TailStart,
    Tile: tl.constexpr,
    Width: tl.constexpr,
    Rank: tl.constexpr,
    Gradient: tl.constexpr,
    Block: tl.constexpr,
):
    tile = tl.program_id(0) * Block + tl.arange(0, Block)
    valid = tile < N
    owner = tl.load(Owners + tile, valid, 0).to(tl.int64)
    first = tl.maximum(tl.load(Source + tile * Tile, valid, 0), 0).to(tl.int64)
    idx = tile.to(tl.int64)
    if Gradient:
        incomplete = tl.load(Source + tile * Tile + Tile - 1, valid, -1) < 0
        wide = tl.where(
            incomplete,
            (Edge + owner * Tile * Width).to(tl.int64),
            (X + first * Width).to(tl.int64),
        )
        other = Other + idx * Tile * Rank
        output = Out + idx * Width * Rank
    else:
        wide = tl.where(
            first + Tile <= Rows,
            (X + first * Width).to(tl.int64),
            (Edge + (first - TailStart) * Width).to(tl.int64),
        )
        other = Other + owner * Width * Rank
        output = Out + idx * Tile * Rank
    tl.store(Ptrs + idx, wide, valid)
    tl.store(Ptrs + N + idx, other.to(tl.int64), valid)
    tl.store(Ptrs + 2 * N + idx, output.to(tl.int64), valid)


def make_pointers(x, edge, other, out, source, owners, tile, rank, gradient):
    n = owners.numel()
    pointers = owners.new_empty((3, n), dtype=torch.int64)
    _make_pointers[(triton.cdiv(n, 128),)](
        x,
        edge,
        other,
        out,
        source,
        owners,
        pointers,
        n,
        x.size(0),
        max(0, x.size(0) - tile),
        tile,
        x.size(1),
        rank,
        gradient,
        128,
    )
    return pointers.unbind(0)


def contract_rows(x, weight, owners, source, tile, *, fused_pointers=False):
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
        rows = x.size(0)
        # Rows past an expert's end have independent outputs and are discarded.
        # Protect the final partial tile from reading beyond the allocation.
        tail_start = max(0, rows - tile)
        tail = F.pad(x[tail_start:], (0, 0, 0, tile - 1))
        if fused_pointers:
            xp, wp, yp = make_pointers(
                x, tail, weight, out, source, owners, tile, rank, False
            )
        else:
            first = source[:, 0].long().clamp_min_(0)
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


def weight_gradient(
    wide, narrow, owners, source, bounds, transposed, *, fused_pointers=False
):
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
        if fused_pointers:
            wp, nptr, pp = make_pointers(
                wide, edges, narrow, partial, source, owners, tile, rank, True
            )
        else:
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


@cache
def ordered_gradient_kernel():
    fn = ctypes.CDLL(
        str(Path(__file__).parent / "build/libinkling_wgrad.so")
    ).inkling_wgrad
    fn.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
    fn.restype = ctypes.c_int
    return fn


def ordered_gradient(wide, narrow, ends, bounds, transposed, *, tuning=4):
    experts = ends.numel()
    if (
        not wide.is_cuda
        or wide.ndim != 2
        or narrow.ndim != 3
        or narrow.shape[1:] != (128, 16)
        or wide.dtype != torch.bfloat16
        or narrow.dtype != torch.bfloat16
        or ends.shape != (experts,)
        or bounds.shape != (experts + 1,)
        or ends.dtype != torch.int32
        or bounds.dtype != torch.int32
        or any(
            t.device != wide.device or not t.is_contiguous()
            for t in (wide, narrow, ends, bounds)
        )
    ):
        raise ValueError(
            "expected compact BF16 token rows, padded rank-16 tiles and contiguous int32 expert boundaries"
        )
    width = wide.size(1)
    shape = (16, width) if transposed else (width, 16)
    out = wide.new_empty((experts, *shape))
    with torch.cuda.device(wide.device):
        stream = torch.cuda.current_stream()
        buffers = (wide, narrow, ends, bounds, out)
        rc = ordered_gradient_kernel()(
            *(t.data_ptr() for t in buffers),
            experts,
            width,
            transposed,
            tuning,
            stream.cuda_stream,
        )
        if rc:
            raise RuntimeError(
                f"ordered expert weight gradient returned CUDA status {rc}"
            )
        for t in buffers:
            t.record_stream(stream)
    return out

"""Packed variable-length expert projections, with one shared master per expert."""

import ctypes
import os
from contextlib import nullcontext
from functools import cache
from pathlib import Path
from weakref import ref

import torch

from inkling_model import TILE_EPILOGUES
from inkling_weights import scale_product, token_operands
from native import current_trace, trace_launches


def grouped_kernel_name():
    name = os.environ.get("INKLING_GROUPED_KERNEL", "cooperative")
    if name not in ("cooperative", "pingpong", "row-gain"):
        raise ValueError("expected cooperative, pingpong or row-gain grouped kernel")
    return name


def library():
    return grouped_library(grouped_kernel_name())


@cache
def grouped_library(name):
    suffix = "" if name == "cooperative" else "-" + name
    lib = ctypes.CDLL(
        str(Path(__file__).parent / f"build/libinkling_grouped{suffix}.so")
    )
    ptr = ctypes.c_void_p
    lib.grouped_metadata_bytes.argtypes = []
    lib.grouped_metadata_bytes.restype = ctypes.c_size_t
    lib.grouped_weight_scales.argtypes = [ptr, ptr] + [ctypes.c_int] * 3 + [ptr]
    product_args = [ptr] * 10 + [ctypes.c_size_t] + [ctypes.c_int] * 6 + [ptr]
    if name == "row-gain":
        lib.grouped_product_row_gain.argtypes = [ptr, *product_args]
    else:
        lib.grouped_product.argtypes = product_args
    return lib


@cache
def scale_kernels(name):
    lib = grouped_library(name)
    ptr = ctypes.c_void_p
    lib.grouped_pack_tokens.argtypes = [ptr] * 5 + [ctypes.c_int] * 4 + [ptr]
    lib.grouped_pack_tokens.restype = ctypes.c_int
    lib.grouped_arrange_scales.argtypes = [ptr] * 3 + [ctypes.c_int] * 3 + [ptr]
    lib.grouped_arrange_scales.restype = ctypes.c_int
    return lib


def grouped_pack(x, ends, n):
    """Pack sorted rows using cumulative expert counts whose last entry is the row count."""
    rows, k = x.shape
    groups = ends.numel()
    if (
        not x.is_cuda
        or x.numel() == 0
        or k % 64
        or n <= 0
        or ends.shape != (groups,)
        or not 0 < groups <= 128
        or ends.device != x.device
        or ends.dtype != torch.int32
        or not ends.is_contiguous()
    ):
        raise ValueError(
            "invalid input rows or expert boundaries for grouped FP4 packing"
        )
    x = x.bfloat16().contiguous()
    q = x.new_empty((1, rows, k // 2), dtype=torch.uint8)
    scales = q.new_empty(((rows + 127) // 128 + groups) * 128 * (k // 16))
    gains = x.new_empty((1, rows, 1), dtype=torch.float32)
    with torch.cuda.device(x.device):
        stream = torch.cuda.current_stream()
        rc = scale_kernels(grouped_kernel_name()).grouped_pack_tokens(
            *(t.data_ptr() for t in (x, q, scales, gains, ends)),
            groups,
            rows,
            n,
            k,
            stream.cuda_stream,
        )
        if rc:
            raise RuntimeError(f"grouped activation pack returned CUDA status {rc}")
        for t in (x, ends):
            t.record_stream(stream)
    return q, scales, gains


def weight_scales(master, scales, transpose, stream):
    entries = master.__dict__.setdefault("_grouped_layouts", {})
    key = (grouped_kernel_name(), transpose)
    previous = entries.get(key)
    version = None if torch.is_inference(scales) else scales._version
    if (
        previous
        and previous[0]() is scales
        and version is not None
        and previous[1] == version
    ):
        if stream != previous[4]:
            stream.wait_event(previous[3])
        return previous[2]
    experts, n, blocks = scales.shape
    arranged = scales.new_empty(experts * ((n + 127) // 128) * 128 * blocks)
    rc = library().grouped_weight_scales(
        scales.data_ptr(),
        arranged.data_ptr(),
        experts,
        n,
        blocks * 16,
        stream.cuda_stream,
    )
    if rc:
        raise RuntimeError(f"grouped weight scale layout returned {rc}")
    if version is not None:
        ready = stream.record_event()
        entries[key] = (ref(scales), version, arranged, ready, stream)
    return arranged


def product(x, ends, master, transpose, packed=None):
    """Multiply sorted rows. Ends are the inclusive-prefix lengths from routing."""
    bq, sb, bg = master.operands(transpose)
    e, n, half_k = bq.shape
    rows, k = x.shape
    if (
        not 1 <= e <= 128
        or n <= 0
        or k <= 0
        or k != half_k * 2
        or k % 64
        or n % 8
        or rows < 1
        or x.device != ends.device
        or x.device != bq.device
        or ends.shape != (e,)
        or ends.dtype != torch.int32
        or not ends.is_contiguous()
        or not x.is_cuda
        or sb.shape != (e, n, k // 16)
        or bg.shape != (e,)
        or bq.dtype != torch.uint8
        or sb.dtype != torch.uint8
        or bg.dtype != torch.float32
        or bq.data_ptr() % 16
        or any(t.device != x.device or not t.is_contiguous() for t in (bq, sb, bg))
    ):
        raise ValueError("unsupported grouped expert operands")
    if packed is None and os.getenv("INKLING_DIRECT_SCALES", "0") == "1":
        aq, swa, gains = grouped_pack(x, ends, n)
        sa = None
    else:
        (aq, sa, _), gains = (
            packed if packed is not None else token_operands(x.unsqueeze(0))
        )
        swa = sa.new_empty(((rows + 127) // 128 + e) * 128 * (k // 16))
    with torch.cuda.device(x.device):
        stream = torch.cuda.current_stream()
        records = current_trace()
        if records is not None:
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record(stream)
        swb = weight_scales(master, sb, transpose, stream)
        y = x.new_empty((rows, n), dtype=torch.bfloat16)
        meta = swa.new_empty(library().grouped_metadata_bytes())
        workspace = swa.new_empty(1 << 20)
        tensors = (aq, bq, sa, swb, bg, ends, swa, y, meta, workspace)
        fused_gain = grouped_kernel_name() == "row-gain"
        if fused_gain:
            if packed is not None and (
                gains.dtype != torch.float32
                or gains.device != x.device
                or gains.shape != (1, rows, 1)
                or not gains.is_contiguous()
            ):
                raise ValueError(
                    "expected one contiguous FP32 activation gain per routed row"
                )
            launch = library().grouped_product_row_gain
            tensors = (gains, *tensors)
        else:
            launch = library().grouped_product
        rc = launch(
            *(t.data_ptr() if t is not None else None for t in tensors),
            workspace.numel(),
            e,
            rows,
            n,
            k,
            x.device.index,
            torch.cuda.get_device_properties(x.device).multi_processor_count,
            stream.cuda_stream,
        )
        if rc:
            raise RuntimeError(f"variable-length CUTLASS GEMM returned {rc}")
        for t in (*tensors, sb):
            if t is not None:
                t.record_stream(stream)
        if records is not None:
            end.record(stream)
            records.append(
                (
                    begin,
                    end,
                    {
                        "kernel": "grouped_cutlass_sm121a",
                        "schedule": grouped_kernel_name(),
                        "experts": e,
                        "assignments": rows,
                        "n": n,
                        "k": k,
                        "transpose": transpose,
                    },
                )
            )
        return y if fused_gain else scale_product(y.unsqueeze(0), gains)[0]


class GroupedBase(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, ends, master, packed=None):
        ctx.master = master
        ctx.trace = current_trace()
        ctx.save_for_backward(ends)
        return product(x, ends, master, False, packed)

    @staticmethod
    def backward(ctx, dy):
        (ends,) = ctx.saved_tensors
        with trace_launches(ctx.trace) if ctx.trace is not None else nullcontext():
            return (product(dy.contiguous(), ends, ctx.master, True), None, None, None)[
                : len(ctx.needs_input_grad)
            ]


def adapter_tiles(groups, ends, tile=128, *, trim=False):
    """Map sorted active assignments into fixed-size, expert-owned BMM tiles."""
    starts = torch.nn.functional.pad(ends[:-1], (1, 0))
    tile_counts = (ends - starts + tile - 1) // tile
    tile_ends = tile_counts.cumsum(0, dtype=torch.int32)
    # The static bound permits capture. The trimmed variant pays one host sync
    # per layer to avoid scheduling unused tiles in all subsequent products.
    capacity = int(tile_ends[-1]) if trim else groups.numel() // tile + ends.numel()
    tile_ids = torch.arange(capacity, device=ends.device, dtype=torch.int32)
    owners = torch.searchsorted(tile_ends, tile_ids, right=True).clamp_max(
        ends.numel() - 1
    )
    row_ids = torch.arange(groups.numel(), device=ends.device)
    slots = (tile_ends - tile_counts)[groups].long() * tile + row_ids - starts[groups]
    return owners, slots, tile


class TiledLinearFP32Grad(torch.autograd.Function):
    """Accumulate each expert's weight gradient in FP32 across row tiles."""

    @staticmethod
    def forward(ctx, x, weight, owners):
        selected = weight.index_select(0, owners)
        ctx.save_for_backward(x, selected, owners)
        ctx.experts = weight.size(0)
        return torch.bmm(x, selected.transpose(1, 2))

    @staticmethod
    def backward(ctx, dy):
        x, selected, owners = ctx.saved_tensors
        grad = tiled_weight_grad(dy, x, owners, ctx.experts)
        return torch.bmm(dy, selected), grad, None


def tiled_weight_grad(dy, x, owners, experts, bounds=None):
    partial = torch.bmm(dy.transpose(1, 2), x, out_dtype=torch.float32)
    if bounds is not None:
        from inkling_tile_epilogue import tile_gradient

        return tile_gradient(partial, bounds)
    summed = partial.new_zeros((experts, *partial.shape[1:]))
    summed.index_add_(0, owners, partial)
    return summed.to(x.dtype)


def pad_rows(x, owners, slots, tile):
    padded = x.new_zeros(owners.numel() * tile, x.size(-1))
    padded.index_copy_(0, slots, x)
    return padded.view(owners.numel(), tile, -1)


class CompactTiledAdapter(torch.autograd.Function):
    """Save active inputs and the rank-sized intermediate across the two LoRA products."""

    @staticmethod
    def forward(ctx, x, a, b, owners, slots, tile):
        padded = pad_rows(x, owners, slots, tile)
        middle = torch.bmm(padded, a.index_select(0, owners).transpose(1, 2))
        out = torch.bmm(middle, b.index_select(0, owners).transpose(1, 2))
        ctx.save_for_backward(x, a, b, owners, slots, middle)
        return out.flatten(0, 1).index_select(0, slots)

    @staticmethod
    def backward(ctx, dy):
        x, a, b, owners, slots, middle = ctx.saved_tensors
        tile = middle.size(1)
        d_out = pad_rows(dy, owners, slots, tile)
        db = tiled_weight_grad(d_out, middle, owners, b.size(0))
        d_mid = torch.bmm(d_out, b.index_select(0, owners))
        da = tiled_weight_grad(
            d_mid, pad_rows(x, owners, slots, tile), owners, a.size(0)
        )
        dx = (
            torch.bmm(d_mid, a.index_select(0, owners))
            .flatten(0, 1)
            .index_select(0, slots)
        )
        return dx, da, db, None, None, None


def tiled_adapter(layer, x, layout, fp32_grad=False):
    owners, slots, tile = layout
    if fp32_grad == "compact":
        return CompactTiledAdapter.apply(x, layer.a, layer.b, owners, slots, tile)
    padded = pad_rows(x, owners, slots, tile)
    if fp32_grad:
        middle = TiledLinearFP32Grad.apply(padded, layer.a, owners)
        out = TiledLinearFP32Grad.apply(middle, layer.b, owners)
    else:
        middle = torch.bmm(padded, layer.a.index_select(0, owners).transpose(1, 2))
        out = torch.bmm(middle, layer.b.index_select(0, owners).transpose(1, 2))
    return out.flatten(0, 1).index_select(0, slots)


def projection(
    layer, x, ends, segmented=False, layout=None, fp32_grad=False, packed=None
):
    x = x.bfloat16().contiguous()
    if layer.rank and (
        getattr(layer.a, "_packed_route", False)
        or getattr(layer.a, "_packed_proxy", False)
    ):
        from inkling_packed_projection import PackedProjection

        if fp32_grad != "ordered-grad" or layout is None or len(layout) != 6:
            raise ValueError("packed proxy requires the ordered expert layout")
        return PackedProjection.apply(x, layer.a, layer.b, layer, layout, packed)
    joint_mode = os.getenv("INKLING_JOIN_EXPERT_DX")
    join_dx = (
        joint_mode in ("1", "stream", "both", "reuse")
        and torch.is_grad_enabled()
        and fp32_grad == "ordered-grad"
        and layer.rank == 16
        and layer.rows == layer.master.codes.size(1)
        and layout is not None
        and len(layout) == 6
        and x.size(1) % 8 == 0
        and layer.b.size(1) % 8 == 0
        and all(t.data_ptr() % 16 == 0 for t in (x, layer.a, layer.b))
        and x.is_contiguous()
        and layer.a.is_contiguous()
        and layer.b.is_contiguous()
    )
    if join_dx and joint_mode in ("both", "reuse"):
        from inkling_tile_epilogue import TiledProjection, pending_product

        @torch.no_grad()
        def compute():
            return product(x, ends, layer.master, False, packed)

        with pending_product(compute, x, ends, joint_mode == "both") as base:
            return TiledProjection.apply(
                base,
                x,
                layer.a,
                layer.b,
                *layout[:4],
                layer.factor,
                fp32_grad,
                *layout[4:],
                layer.master,
                joint_mode == "both",
            )
    y = GroupedBase.apply(x.detach() if join_dx else x, ends, layer.master, packed)
    if layer.rows != y.shape[1]:
        y = y[:, : layer.rows]
    if layer.rank:
        if fp32_grad == "device" and layer.rank == 16:
            from inkling_device_adapter import DeviceProjection

            owners, _, _, source = layout
            return DeviceProjection.apply(
                y, x, layer.a, layer.b, ends, owners, source, layer.factor
            )
        if fp32_grad in TILE_EPILOGUES:
            from inkling_tile_epilogue import TiledProjection

            gradient_args = (layer.master, joint_mode == "stream") if join_dx else ()
            return TiledProjection.apply(
                y,
                x,
                layer.a,
                layer.b,
                *layout[:4],
                layer.factor,
                fp32_grad,
                *layout[4:],
                *gradient_args,
            )
        if layout is not None:
            delta = tiled_adapter(layer, x, layout, fp32_grad)
        elif segmented and layer.rank == 16 and layer.rows % 16 == 0:
            from inkling_adapter import SegmentedLinear

            middle = SegmentedLinear.apply(x, layer.a, ends)
            delta = SegmentedLinear.apply(middle, layer.b, ends)
        else:
            middle = torch._grouped_mm(x, layer.a.transpose(1, 2), offs=ends)
            delta = torch._grouped_mm(middle, layer.b.transpose(1, 2), offs=ends)
        y = y + layer.factor * delta
    return y


@cache
def activation_kernel():
    fn = ctypes.CDLL(
        str(Path(__file__).parent / "build/libinkling_unpack.so")
    ).inkling_capped_swiglu
    fn.argtypes = [ctypes.c_void_p] * 3 + [
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_void_p,
    ]
    return fn


def activation_op(x, dy, gate_cap, up_cap):
    width = x.shape[-1] // 2
    if (
        x.dtype != torch.bfloat16
        or not x.is_cuda
        or not x.is_contiguous()
        or x.shape[-1] != 2 * width
    ):
        raise ValueError("expected a contiguous BF16 gate/up tensor")
    out = torch.empty_like(x) if dy is not None else x.new_empty((*x.shape[:-1], width))
    with torch.cuda.device(x.device):
        stream = torch.cuda.current_stream()
        if dy is not None:
            if (
                dy.shape != (*x.shape[:-1], width)
                or dy.device != x.device
                or dy.dtype != x.dtype
            ):
                raise ValueError("invalid SwiGLU upstream gradient")
            dy = dy.contiguous()
            dy.record_stream(stream)
        rc = activation_kernel()(
            x.data_ptr(),
            dy.data_ptr() if dy is not None else None,
            out.data_ptr(),
            x.numel() // 2,
            width,
            gate_cap,
            up_cap,
            stream.cuda_stream,
        )
        if rc:
            raise RuntimeError(f"capped SwiGLU returned {rc}")
        x.record_stream(stream)
    return out


class CappedSwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gate_cap, up_cap):
        ctx.save_for_backward(x)
        ctx.caps = (gate_cap, up_cap)
        return activation_op(x, None, gate_cap, up_cap)

    @staticmethod
    def backward(ctx, dy):
        (x,) = ctx.saved_tensors
        return activation_op(x, dy, *ctx.caps), None, None


def inverse_permutation(order):
    restore = torch.empty_like(order)
    restore.scatter_(0, order, torch.arange(order.numel(), device=order.device))
    return restore


def routed(experts, x, indices, weights):
    compact_keys = (
        torch.is_grad_enabled()
        and os.getenv("INKLING_ROUTE_ORDER") == "1"
        and experts.tiled_adapter == "ordered-grad"
        and experts.gather_input
        and indices.size(1) == 8
        and 8 <= experts.count <= 255
        and indices.is_cuda
    )
    keys = indices.flatten()
    groups, order = (keys.to(torch.uint8) if compact_keys else keys).sort(stable=True)
    # searchsorted has fixed output size, so the host never reads an expert count.
    ids = torch.arange(experts.count, device=x.device, dtype=groups.dtype)
    ends = torch.searchsorted(groups, ids, right=True, out_int32=True)
    restore, packed = None, None
    if (
        experts.gather_input
        and indices.size(1) == 8
        and x.dtype in (torch.bfloat16, torch.float32)
    ):
        from inkling_combine import GatherInput

        if compact_keys:
            from inkling_route_order import direct_inverse

            restore = direct_inverse(order)
        else:
            restore = inverse_permutation(order)
        if (
            os.getenv("INKLING_GATHER_PACK") == "1"
            and torch.is_grad_enabled()
            and x.size(1) % 16 == 0
            and not experts.pack_routed_input
        ):
            routed_x, q, scales, gains = GatherInput.apply(x, order, restore, True)
            packed = (q, scales, gains.new_ones(1)), gains
        else:
            routed_x = GatherInput.apply(x, order, restore)
    else:
        routed_x = x.index_select(0, order // indices.size(1))
    layout = None
    fp32_grad = False if experts.tiled_adapter == "bf16" else experts.tiled_adapter
    if experts.tiled_adapter and (experts.up.rank or experts.down.rank):
        if fp32_grad in ("pointer-layout", "stream-grad", "ordered-grad"):
            from inkling_pointer import pointer_layout

            layout = pointer_layout(
                ends,
                groups.numel(),
                fixed_capacity=(
                    fp32_grad == "ordered-grad"
                    and (
                        os.getenv("INKLING_FIXED_TILES", "0") == "1"
                        or torch.cuda.is_current_stream_capturing()
                    )
                ),
            )
            if fp32_grad in ("stream-grad", "ordered-grad"):
                layout = (*layout, ends)
        else:
            trim = fp32_grad in (
                "epilogue-trim",
                "direct",
                "tile-sum",
                "serial",
                "pointer",
                "pointer-grad",
                "pointer-meta",
            )
            layout = adapter_tiles(groups, ends, trim=trim)
            if fp32_grad in TILE_EPILOGUES:
                from inkling_tile_epilogue import tile_sources

                layout = (*layout, tile_sources(*layout))
    if experts.pack_routed_input and indices.size(1) == 8:
        if restore is None:
            restore = inverse_permutation(order)
        packed = token_operands(x.unsqueeze(0), restore=restore)
    pair = projection(
        experts.up, routed_x, ends, experts.segmented_adapter, layout, fp32_grad, packed
    )
    if experts.fused_swiglu:
        kernel = CappedSwiGLU
        if experts.fused_swiglu in ("lookup", "lookup-scalar", "lookup-replay"):
            from inkling_swiglu_lut import (
                LookupSwiGLU,
                ReplaySwiGLU,
                ScalarLookupSwiGLU,
            )

            kernel = {
                "lookup": LookupSwiGLU,
                "lookup-scalar": ScalarLookupSwiGLU,
                "lookup-replay": ReplaySwiGLU,
            }[experts.fused_swiglu]
        active = kernel.apply(
            pair, experts.act_fn.gate_softcap.softcap, experts.act_fn.up_softcap.softcap
        )
    else:
        active = experts.act_fn(*pair.chunk(2, -1))
    values = projection(
        experts.down, active, ends, experts.segmented_adapter, layout, fp32_grad
    )
    if restore is None:
        restore = inverse_permutation(order)
    if experts.fused_combine in ("ordered", "ordered-dx") and indices.size(1) == 8:
        from inkling_combine import OrderedCombine

        return OrderedCombine.apply(
            values, restore, weights, x.dtype, experts.fused_combine == "ordered-dx"
        )
    if experts.fused_combine is True:
        from inkling_combine import Combine

        return Combine.apply(values, restore, weights, x.dtype)
    values = values.index_select(0, restore).reshape(*indices.shape, -1)
    return (values.float() * weights.float().unsqueeze(-1)).sum(1).to(x.dtype)

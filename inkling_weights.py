"""Row-scaled NVFP4 masters compatible with Inkling's released expert layout."""

import ctypes
import os
from contextlib import nullcontext
from functools import cache
from pathlib import Path

import torch
from torch import nn

from native import current_trace, gemm, trace_launches
from weights import activation, decode, pack_codes

_pack_tokens = ctypes.CDLL(str(Path(__file__).parent / "build/libnvfp4.so")).pack_tokens
_pack_tokens.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
_indexed = ctypes.CDLL(str(Path(__file__).parent / "build/libnvfp4.so")).launch_indexed
_indexed.argtypes = [ctypes.c_void_p] * 8 + [ctypes.c_int] * 4 + [ctypes.c_void_p]

USE_FUSED_UNPACK = os.environ.get("INKLING_FUSED_UNPACK", "1") == "1"
USE_REGISTER_PACK = os.getenv("INKLING_REGISTER_PACK", "0") == "1"
USE_NATIVE_TRANSPOSE = os.environ.get("INKLING_NATIVE_TRANSPOSE", "0") == "1"


@cache
def transpose_kernel():
    fn = ctypes.CDLL(
        str(Path(__file__).parent / "build/libinkling_unpack.so")
    ).inkling_transpose_master
    fn.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
    fn.restype = ctypes.c_int
    return fn


@cache
def row_scale_kernel():
    fn = ctypes.CDLL(
        str(Path(__file__).parent / "build/libinkling_unpack.so")
    ).inkling_row_scale
    fn.argtypes = [ctypes.c_void_p] * 2 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
    fn.restype = ctypes.c_int
    return fn


def fused_row_scale_enabled():
    setting = os.environ.get("INKLING_FUSED_ROW_SCALE")
    if setting == "0":
        return False
    if setting not in (None, "1"):
        raise ValueError("INKLING_FUSED_ROW_SCALE must be 0 or 1")
    try:
        row_scale_kernel()
    except (AttributeError, OSError) as exc:
        if setting == "1":
            raise RuntimeError(
                "rebuild the Inkling CUDA kernels with build.sh"
            ) from exc
        return False
    return True


USE_FUSED_ROW_SCALE = fused_row_scale_enabled()


def scale_product(product, gains):
    """Consume the fresh, contiguous BF16 kernel output inside the custom product."""
    e, m, n = product.shape
    if not USE_FUSED_ROW_SCALE or not (0 < e <= 65535 and 0 < m <= 65535 and n > 0):
        return (product.float() * gains).bfloat16()
    if (
        product.dtype != torch.bfloat16
        or gains.dtype != torch.float32
        or gains.shape != (e, m, 1)
        or not product.is_cuda
        or gains.device != product.device
        or not product.is_contiguous()
        or not gains.is_contiguous()
    ):
        raise ValueError("invalid operands for native token row scaling")
    with torch.cuda.device(product.device):
        stream = torch.cuda.current_stream()
        status = row_scale_kernel()(
            product.data_ptr(), gains.data_ptr(), e, m, n, stream.cuda_stream
        )
        if status:
            raise RuntimeError(f"row scale kernel returned CUDA status {status}")
        gains.record_stream(stream)
    return product


@cache
def unpack_kernel():
    fn = ctypes.CDLL(
        str(Path(__file__).parent / "build/libinkling_unpack.so")
    ).inkling_unpack
    fn.argtypes = (
        [ctypes.c_void_p] * 4 + [ctypes.c_size_t] * 2 + [ctypes.c_int, ctypes.c_void_p]
    )
    fn.restype = ctypes.c_int
    return fn


def unpack_value(q, s, g, dtype):
    if not USE_FUSED_UNPACK or q.is_meta:
        return decode(q, s, g).to(dtype)
    if (
        not q.is_cuda
        or q.dtype != torch.uint8
        or s.dtype != torch.uint8
        or g.dtype != torch.float32
        or dtype not in (torch.bfloat16, torch.float32)
        or not all(t.is_contiguous() and t.device == q.device for t in (q, s, g))
        or q.ndim != 3
        or g.shape != (q.size(0),)
        or q.size(-1) % 8
        or s.shape != (*q.shape[:2], q.size(2) // 8)
    ):
        raise ValueError("invalid Inkling packed value operands")
    out = q.new_empty((*q.shape[:2], q.size(2) * 2), dtype=dtype)
    if not q.numel():
        return out
    with torch.cuda.device(q.device):
        stream = torch.cuda.current_stream()
        rc = unpack_kernel()(
            *(t.data_ptr() for t in (q, s, g, out)),
            q.numel(),
            q.numel() // q.size(0),
            int(dtype == torch.bfloat16),
            stream.cuda_stream,
        )
        if rc:
            raise RuntimeError(f"unpack kernel returned CUDA status {rc}")
        for t in (q, s, g):
            t.record_stream(stream)
    return out


@cache
def register_pack_kernel():
    fn = ctypes.CDLL(
        str(Path(__file__).parent / "build/libinkling_token_block.so")
    ).pack_token_blocks
    fn.argtypes = _pack_tokens.argtypes
    fn.restype = ctypes.c_int
    return fn


@cache
def routed_pack_kernel():
    fn = ctypes.CDLL(
        str(Path(__file__).parent / "build/libnvfp4.so")
    ).pack_routed_tokens
    fn.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
    fn.restype = ctypes.c_int
    return fn


def token_operands(x, *, restore=None):
    x = x.bfloat16().contiguous()
    e, m, k = x.shape
    if not x.is_cuda or k % 16 or not e * m:
        raise ValueError("expected nonempty CUDA token rows, width divisible by 16")
    out_rows = m
    if restore is not None:
        if (
            e != 1
            or restore.shape != (m * 8,)
            or restore.device != x.device
            or restore.dtype != torch.int64
            or not restore.is_contiguous()
        ):
            raise ValueError(
                "expected a contiguous eight-way inverse routing permutation"
            )
        out_rows *= 8
    q = x.new_empty(e, out_rows, k // 2, dtype=torch.uint8)
    s = x.new_empty(e, out_rows, k // 16, dtype=torch.uint8)
    outer = x.new_empty(e, out_rows, 1, dtype=torch.float32)
    with torch.cuda.device(x.device):
        stream = torch.cuda.current_stream()
        pointers = (x.data_ptr(), q.data_ptr(), s.data_ptr(), outer.data_ptr())
        if restore is None:
            kernel = (
                register_pack_kernel()
                if USE_REGISTER_PACK and k <= 4096 and x.data_ptr() % 16 == 0
                else _pack_tokens
            )
            rc = kernel(*pointers, e * m, k, stream.cuda_stream)
        else:
            rc = routed_pack_kernel()(
                *pointers, restore.data_ptr(), m, k, stream.cuda_stream
            )
            restore.record_stream(stream)
        if rc:
            raise RuntimeError(f"per-token NVFP4 pack returned CUDA status {rc}")
        x.record_stream(stream)
    return (q, s, x.new_ones(e, dtype=torch.float32)), outer


def decoded_tokens(x):
    operands, outer = token_operands(x)
    return (decode(*operands) * outer).bfloat16()


class TokenProduct(torch.autograd.Function):
    @staticmethod
    def product(x, master, transpose):
        operands, gains = token_operands(x)
        prefer_cutlass = (
            transpose
            and x.size(-1) >= 131072
            and os.getenv("INKLING_HEAD_CUTLASS") == "1"
        )
        prepare = None
        if os.getenv("INKLING_DENSE_SCALES") == "1" and x.size(0) == 1:
            from inkling_grouped import weight_scales

            def prepare(scales, stream):
                return weight_scales(master, scales, transpose, stream)

        return scale_product(
            gemm(
                operands,
                master.operands(transpose),
                prefer_cutlass=prefer_cutlass,
                prepare_scales=prepare,
            ),
            gains,
        )

    @staticmethod
    def forward(ctx, x, master):
        ctx.master = master
        ctx.trace = current_trace()
        return TokenProduct.product(x, master, False)

    @staticmethod
    def backward(ctx, dy):
        with trace_launches(ctx.trace) if ctx.trace is not None else nullcontext():
            return TokenProduct.product(dy, ctx.master, True), None


class RowMaster(nn.Module):
    """One E2M1 payload, E4M3 scales per 16 columns and an FP32 scale per expert."""

    def __init__(self, experts, rows, cols, device):
        super().__init__()
        if cols % 16:
            raise ValueError("column count must be divisible by 16")
        self.register_buffer(
            "codes",
            torch.empty(experts, rows, cols // 2, dtype=torch.uint8, device=device),
        )
        self.register_buffer(
            "scales",
            torch.empty(experts, rows, cols // 16, dtype=torch.uint8, device=device),
        )
        self.register_buffer(
            "global_scale", torch.empty(experts, dtype=torch.float32, device=device)
        )
        self.register_buffer("transpose_codes", None, persistent=False)
        self.register_buffer("transpose_scales", None, persistent=False)

    def _clear_derived(self):
        self.transpose_codes = self.transpose_scales = None
        self.__dict__.pop("_grouped_layouts", None)
        self.__dict__.pop("_transpose_ready", None)

    def __getstate__(self):
        # CUDA events and stream-local layouts belong to this instance. Rebuild
        # them lazily in a copied or deserialized master from its packed values.
        state = super().__getstate__()
        state.pop("_grouped_layouts", None)
        state.pop("_transpose_ready", None)
        state["_buffers"] = {
            **state["_buffers"],
            "transpose_codes": None,
            "transpose_scales": None,
        }
        return state

    def _apply(self, fn, recurse=True):
        self._clear_derived()
        return super()._apply(fn, recurse=recurse)

    def _load_from_state_dict(self, *args, **kwargs):
        self._clear_derived()
        return super()._load_from_state_dict(*args, **kwargs)

    @classmethod
    @torch.no_grad()
    def from_float(cls, weight, pad_rows=False):
        weight = weight.detach().view(-1, *weight.shape[-2:])
        experts, rows, cols = weight.shape
        padded = (rows + 63) // 64 * 64 if pad_rows else rows
        obj = cls(experts, padded, cols, weight.device)
        if weight.is_meta:
            return obj
        obj.codes.zero_()
        obj.scales.zero_()
        for i in range(experts):
            obj.global_scale[i] = weight[i].abs().amax().float().clamp_min(1e-20) / 2688
            for first in range(0, rows, 256):
                block = weight[i : i + 1, first : first + 256]
                q, s, _ = activation(block, obj.global_scale[i : i + 1])
                end = first + block.size(1)
                obj.codes[i : i + 1, first:end].copy_(q)
                obj.scales[i : i + 1, first:end].copy_(s)
        return obj

    @classmethod
    @torch.no_grad()
    def from_release(cls, reader, prefix):
        """Import exactly the published NVFP4 codes, including the w13 row permutation."""
        shape = reader.get_slice(prefix).get_shape()
        obj = cls(shape[0], shape[1], 2 * shape[2], "cuda")
        factor = (
            reader.get_tensor(prefix + "_amax").float()
            / reader.get_tensor(prefix + "_outer_scale_denominator").float()
        )
        obj.global_scale.copy_(factor.reshape_as(obj.global_scale))
        for name, target in ((prefix, obj.codes), (prefix + "_scale", obj.scales)):
            src = reader.get_slice(name)
            for i in range(shape[0]):
                raw = src[i].view(torch.uint8)
                if prefix.endswith("w13_weight"):
                    half = shape[1] // 2
                    target[i, :half].copy_(raw[0::2])
                    target[i, half:].copy_(raw[1::2])
                else:
                    target[i].copy_(raw)
        return obj

    def operands(self, transposed=False):
        if not transposed:
            return self.codes, self.scales, self.global_scale
        if self.transpose_codes is not None and "_transpose_ready" in self.__dict__:
            ready, producer = self._transpose_ready
            consumer = torch.cuda.current_stream(self.codes.device)
            if consumer != producer:
                consumer.wait_event(ready)
        if self.transpose_codes is None:
            experts, rows, half_cols = self.codes.shape
            if rows % 64:
                raise ValueError("native input gradients require rows padded to 64")
            tc = self.codes.new_empty(experts, half_cols * 2, rows // 2)
            ts = self.scales.new_empty(experts, half_cols * 2, rows // 16)
            if (
                USE_NATIVE_TRANSPOSE
                and experts <= 65535
                and rows // 16 <= 65535
                and all(
                    t.is_cuda and t.is_contiguous()
                    for t in (self.codes, self.scales, self.global_scale)
                )
            ):
                with torch.cuda.device(self.codes.device):
                    stream = torch.cuda.current_stream()
                    operands = (self.codes, self.scales, self.global_scale, tc, ts)
                    rc = transpose_kernel()(
                        *(t.data_ptr() for t in operands),
                        experts,
                        rows,
                        half_cols * 2,
                        stream.cuda_stream,
                    )
                    if rc:
                        raise RuntimeError(
                            f"transposed NVFP4 master returned CUDA status {rc}"
                        )
                    for t in operands:
                        t.record_stream(stream)
                    self._transpose_ready = stream.record_event(), stream
            else:
                for i in range(experts):
                    g = self.global_scale[i : i + 1]
                    for col in range(0, half_cols * 2, 128):
                        q = self.codes[i : i + 1, :, col // 2 : (col + 128) // 2]
                        s = self.scales[i : i + 1, :, col // 16 : (col + 128) // 16]
                        tile = decode(q, s, g).transpose(1, 2)
                        qt, st, _ = activation(tile, g.clamp_min(1e-30))
                        tc[i, col : col + 128].copy_(qt[0])
                        ts[i, col : col + 128].copy_(st[0])
            self.transpose_codes, self.transpose_scales = tc, ts
        return self.transpose_codes, self.transpose_scales, self.global_scale

    @torch.no_grad()
    def merge(self, a, b, factor, generator, scale_policy="refit"):
        if scale_policy not in ("preserve", "refit"):
            raise ValueError("unknown FP4 merge scale policy")
        self._clear_derived()
        changed = self.codes.new_zeros((), dtype=torch.int64)
        active = b.detach().abs().amax(dim=(1, 2)).nonzero().flatten().tolist()
        levels = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device=a.device)
        for i in active:
            old_g = self.global_scale[i : i + 1].clone()

            def updated(start, i=i, old_g=old_g):
                q = self.codes[i : i + 1, start : start + 256]
                s = self.scales[i : i + 1, start : start + 256]
                tile = decode(q, s, old_g)[0]
                n = max(0, min(tile.size(0), b.size(1) - start))
                if n:
                    tile[:n].addmm_(
                        b[i, start : start + n].float(), a[i].float(), alpha=factor
                    )
                return tile

            maximum = old_g.new_zeros(())
            for start in range(0, self.codes.size(1), 256):
                maximum = torch.maximum(maximum, updated(start).abs().amax())
            g = maximum.clamp_min(1e-20) / 2688
            if scale_policy == "preserve":
                g = torch.maximum(g, old_g[0])
            for start in range(0, self.codes.size(1), 256):
                tile = updated(start).unflatten(-1, (-1, 16))
                s = (
                    (tile.abs().amax(-1) / (6 * g))
                    .clamp(max=448)
                    .to(torch.float8_e4m3fn)
                )
                if scale_policy == "preserve":
                    # Reuse the prior codebook wherever the updated block fits.
                    prior = (
                        self.scales[i, start : start + 256]
                        .view(torch.float8_e4m3fn)
                        .float()
                    )
                    candidate = (
                        (prior * old_g / g)
                        .clamp(max=448)
                        .to(torch.float8_e4m3fn)
                        .float()
                    )
                    fits = tile.abs().amax(-1) <= 6 * candidate * g
                    s = torch.where(fits, candidate, s.float()).to(torch.float8_e4m3fn)
                scale = s.float() * g
                scaled = tile / torch.where(scale > 0, scale, 1.0).unsqueeze(-1)
                mag = scaled.abs().clamp(max=6)
                hi = torch.searchsorted(levels, mag.contiguous()).clamp(max=7)
                lo = (hi - 1).clamp_min(0)
                prob = (mag - levels[lo]) / (levels[hi] - levels[lo]).clamp_min(0.5)
                draw = torch.rand(prob.shape, device=a.device, generator=generator)
                code = torch.where(draw < prob, hi, lo).byte() | (
                    (scaled < 0).byte() << 3
                )
                q = pack_codes(code.flatten(-2))
                old = self.codes[i, start : start + 256]
                diff = old ^ q
                changed += (diff & 15).count_nonzero() + (diff >> 4).count_nonzero()
                old.copy_(q)
                self.scales[i, start : start + 256].copy_(s.view(torch.uint8))
            self.global_scale[i] = g
        return changed, active


class DecodedProduct(torch.autograd.Function):
    """Same canonical weights and same quantized operands, computed with BF16 bmm."""

    @staticmethod
    def forward(ctx, x, master):
        ctx.master = master
        return DecodedProduct.product(x, master, False)

    @staticmethod
    def product(x, master, transpose):
        lhs = decoded_tokens(x)
        q, s, g = master.operands(transpose)
        out = lhs.new_empty(lhs.size(0), lhs.size(1), q.size(1))
        # Decode at most 8M elements at a time. Batch experts into each bmm
        # when their entire matrices fit in that scratch budget.
        cols = q.size(-1) * 2
        rows = min(q.size(1), max(1, 8_388_608 // cols))
        experts = max(1, 8_388_608 // (rows * cols))
        for i in range(0, q.size(0), experts):
            batch = slice(i, i + experts)
            for start in range(0, q.size(1), rows):
                span = slice(start, start + rows)
                w = decode(q[batch, span], s[batch, span], g[batch]).bfloat16()
                out[batch, :, span] = torch.bmm(lhs[batch], w.transpose(1, 2))
        return out

    @staticmethod
    def backward(ctx, dy):
        return DecodedProduct.product(dy, ctx.master, True), None


class CachedBF16Product(torch.autograd.Function):
    """BF16 control: one decoded canonical weight and a view for transposed GEMMs."""

    @staticmethod
    def forward(ctx, x, w):
        ctx.save_for_backward(w)
        return torch.bmm(decoded_tokens(x), w.transpose(1, 2))

    @staticmethod
    def backward(ctx, dy):
        (w,) = ctx.saved_tensors
        return torch.bmm(decoded_tokens(dy), w), None


class InklingProjection(nn.Module):
    def __init__(self, master, rows, rank=0, alpha=32, reference=False):
        super().__init__()
        self.master = master
        self.rows = rows
        self.reference = reference
        self.register_buffer("bf16_control", None, persistent=False)
        self.rank = rank
        if rank:
            e, _, k2 = master.codes.shape
            kw = {"dtype": torch.bfloat16, "device": master.codes.device}
            self.a = nn.Parameter(torch.empty(e, rank, k2 * 2, **kw))
            self.b = nn.Parameter(torch.empty(e, rows, rank, **kw))
            self.factor = alpha / rank
            self.reset()

    def __getattr__(self, name):
        if (
            name in ("a", "b")
            and (factor := self.__dict__.get("_modules", {}).get("packed_" + name))
            is not None
        ):
            return factor.decode()
        return super().__getattr__(name)

    @torch.no_grad()
    def reset(self):
        if "packed_a" in self._modules:
            # Reset authoritative factors, including the scales of all-zero B.
            step = torch.zeros((), device=self.packed_a.codes.device, dtype=torch.int64)
            for name in ("a", "b"):
                factor = self._modules["packed_" + name]
                e, m, k = factor.codes.shape
                value = torch.empty(
                    (e, m, 2 * k), device=factor.codes.device, dtype=torch.bfloat16
                )
                if name == "a":
                    bound = value.size(-1) ** -0.5
                    value.uniform_(-bound, bound)
                else:
                    value.zero_()
                factor.encode(value, step, False)
            return
        self.a.uniform_(-(self.a.size(-1) ** -0.5), self.a.size(-1) ** -0.5)
        self.b.zero_()

    def forward(self, x):
        shape = x.shape
        x = x.reshape(self.master.codes.size(0), -1, shape[-1]).bfloat16()
        if self.bf16_control is None:
            product = DecodedProduct if self.reference else TokenProduct
            y = product.apply(x, self.master)[..., : self.rows]
        else:
            y = CachedBF16Product.apply(x, self.bf16_control)[..., : self.rows]
        if self.rank:
            y = y + self.factor * (
                (x @ self.a.transpose(1, 2)) @ self.b.transpose(1, 2)
            )
        return y.reshape(*shape[:-1], self.rows)

    @torch.no_grad()
    def selected(self, x, ids):
        """Decode-time product, one vector for each token/expert assignment."""
        (aq, asc, ag), gain = token_operands(x.unsqueeze(1))
        bq, bsc, bg = self.master.operands()
        n, k = bq.size(1), x.size(-1)
        if (
            ids.dtype != torch.long
            or ids.shape != (len(x),)
            or ids.device != x.device
            or not ids.is_contiguous()
            or x.device != bq.device
            or k != 2 * bq.size(2)
            or n % 32
            or k % 64
        ):
            raise ValueError("invalid indexed expert operands")
        tensors = (aq, bq, asc, bsc, ag, bg, ids)
        out = x.new_zeros(len(x), n, dtype=torch.bfloat16)
        with torch.cuda.device(x.device):
            stream = torch.cuda.current_stream()
            records = current_trace()
            if records is not None:
                begin, end = (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
                begin.record(stream)
            status = _indexed(
                *(t.data_ptr() for t in (*tensors, out)),
                len(x),
                len(bg),
                n,
                k,
                stream.cuda_stream,
            )
            if status:
                raise RuntimeError(
                    f"indexed expert launch returned CUDA status {status}"
                )
            for t in tensors:
                t.record_stream(stream)
            if records is not None:
                end.record(stream)
                records.append(
                    (
                        begin,
                        end,
                        {
                            "kernel": "indexed_nvfp4_wide",
                            "assignments": len(x),
                            "experts": len(bg),
                            "m": 1,
                            "n": n,
                            "k": k,
                        },
                    )
                )
        y = scale_product(out[:, None], gain)[:, 0, : self.rows]
        if self.rank:
            mid = torch.bmm(x[:, None], self.a[ids].transpose(1, 2))
            y = y + self.factor * torch.bmm(mid, self.b[ids].transpose(1, 2))[:, 0]
        return y

    @torch.no_grad()
    def cache_bf16_control(self):
        q, s, g = self.master.operands()
        self.bf16_control = torch.empty(
            (*q.shape[:2], q.size(2) * 2), device=q.device, dtype=torch.bfloat16
        )
        for i in range(q.size(0)):
            for start in range(0, q.size(1), 512):
                span = slice(start, start + 512)
                self.bf16_control[i, span] = decode(
                    q[i : i + 1, span], s[i : i + 1, span], g[i : i + 1]
                )[0].bfloat16()
        # The benchmark uses this decoded copy for both GEMMs. Retain shapes
        # without charging the control for a second, unused device-resident copy.
        self.master.to("meta")

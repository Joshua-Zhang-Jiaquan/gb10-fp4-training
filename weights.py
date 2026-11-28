"""Canonical packed masters with shared 16x16 weight scales for exact transpose."""

import ctypes
from pathlib import Path

import torch
from native import current_trace, gemm, trace_launches
from torch import nn

_pack = ctypes.CDLL(str(Path(__file__).parent / "build/libnvfp4.so")).pack
_pack.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 2 + [ctypes.c_void_p]


def activation(x, global_scale=None):
    x = x.to(torch.bfloat16).contiguous()
    e, m, k = x.shape
    if not x.is_cuda or k % 16 or not m:
        raise ValueError("expected nonempty CUDA blocks of 16")
    if global_scale is None:
        global_scale = x.detach().abs().amax((1, 2)).float().clamp_min(1e-20) / 2688
    elif (global_scale.shape != (e,) or global_scale.dtype != torch.float32
          or global_scale.device != x.device or not global_scale.is_contiguous()):
        raise ValueError("expected one contiguous FP32 scale per expert on the input device")
    q = torch.empty((e, m, k // 2), device=x.device, dtype=torch.uint8)
    s = torch.empty((e, m, k // 16), device=x.device, dtype=torch.uint8)
    with torch.cuda.device(x.device):
        stream = torch.cuda.current_stream()
        rc = _pack(
            *(t.data_ptr() for t in (x, q, s, global_scale)),
            e,
            m * k // 16,
            stream.cuda_stream,
        )
        if rc:
            raise RuntimeError(f"packing launch failed with CUDA status {rc}")
        x.record_stream(stream)
    return q, s, global_scale


def unpack_codes(q):
    return torch.stack((q & 15, q >> 4), -1).flatten(-2)


def pack_codes(c):
    return (c[..., 0::2] | (c[..., 1::2] << 4)).contiguous()


def decode(q, s, g):
    levels = q.new_tensor(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6],
        dtype=torch.float32,
    )
    # Work blockwise to avoid replicating the scales.
    code = unpack_codes(q).reshape(*s.shape, 16)
    return (
        levels[code.long()] * s.view(torch.float8_e4m3fn).float()[..., None]
    ).flatten(-2) * g[:, None, None]


def encode_rows(x, g, stochastic=False):
    # Shared scale for each square tile permits lossless transposition of the codes.
    e, m, k = x.shape
    if m % 16 or k % 16:
        raise ValueError("master tiles require multiples of 16")
    tile = x.float().reshape(e, m // 16, 16, k // 16, 16)
    scale = (
        (tile.abs().amax((2, 4)) / (6 * g[:, None, None]))
        .clamp(max=448)
        .to(torch.float8_e4m3fn)
    )
    effective = scale.float() * g[:, None, None]
    scaled = tile / torch.where(effective > 0, effective, 1.0)[:, :, None, :, None]
    mag = scaled.abs().clamp(max=6)
    levels = x.new_tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float32)
    hi = torch.searchsorted(levels, mag.contiguous()).clamp(max=7)
    lo = (hi - 1).clamp_min(0)
    p = (mag - levels[lo]) / (levels[hi] - levels[lo]).clamp_min(0.5)
    up = (
        torch.rand_like(p) < p
        if stochastic
        else (p > 0.5) | ((p == 0.5) & ((hi & 1) == 0))
    )
    code = torch.where(up, hi, lo).to(torch.uint8) | ((scaled < 0).to(torch.uint8) << 3)
    return pack_codes(code.reshape(e, m, k)), scale.view(torch.uint8)


class Master(nn.Module):
    def __init__(self, weight):
        super().__init__()
        e, m, k = weight.shape
        g = weight.detach().abs().amax((1, 2)).float().clamp_min(1e-20) / 2688
        self.register_buffer("global_scale", g)
        self.register_buffer(
            "codes", torch.empty(e, m, k // 2, device=g.device, dtype=torch.uint8)
        )
        self.register_buffer(
            "tiles",
            torch.empty(e, m // 16, k // 16, device=g.device, dtype=torch.uint8),
        )
        for i in range(e if not weight.is_meta else 0):
            for start in range(0, m, 256):
                end = min(start + 256, m)
                (
                    self.codes[i : i + 1, start:end],
                    self.tiles[i : i + 1, start // 16 : end // 16],
                ) = encode_rows(weight[i : i + 1, start:end], g[i : i + 1])
        self.register_buffer("transpose_codes", None, persistent=False)
        self.register_buffer("row_scales", None, persistent=False)
        self.register_buffer("transpose_scales", None, persistent=False)

    def operands(self, transposed=False):
        if self.row_scales is None:
            self.row_scales = self.tiles.repeat_interleave(16, 1)
        if not transposed:
            return self.codes, self.row_scales, self.global_scale
        if self.transpose_codes is None:
            e, m, h = self.codes.shape
            self.transpose_codes = self.codes.new_empty(e, h * 2, m // 2)
            for i in range(e):
                self.transpose_codes[i] = pack_codes(unpack_codes(self.codes[i]).T)
            self.transpose_scales = (
                self.tiles.transpose(1, 2).repeat_interleave(16, 1).contiguous()
            )
        return self.transpose_codes, self.transpose_scales, self.global_scale

    @torch.no_grad()
    def merge(self, a, b, alpha):
        # Read the old master while calculating the new scale. Only one tile of
        # the full-rank update is live. Unvisited experts retain original bytes.
        self.transpose_codes = self.transpose_scales = self.row_scales = None
        changed = self.codes.new_zeros((), dtype=torch.int64)
        for i in range(len(a)):
            if not b[i].any():
                continue
            old_g = self.global_scale[i : i + 1].clone()

            def updated(start, end):
                s = self.tiles[i : i + 1, start // 16 : end // 16].repeat_interleave(
                    16, 1
                )
                x = decode(self.codes[i : i + 1, start:end], s, old_g)
                return x + alpha * (b[i, start:end].float() @ a[i].float())

            rows = self.codes.size(1)
            maximum = old_g.new_zeros(1)
            for start in range(0, rows, 256):
                maximum = torch.maximum(
                    maximum, updated(start, min(start + 256, rows)).abs().amax()
                )
            g = maximum.clamp_min(1e-20) / 2688
            for start in range(0, rows, 256):
                end = min(start + 256, rows)
                q, s = encode_rows(updated(start, end), g, True)
                diff = q[0] ^ self.codes[i, start:end]
                changed += (diff & 15).count_nonzero() + (diff >> 4).count_nonzero()
                self.codes[i, start:end] = q[0]
                self.tiles[i, start // 16 : end // 16] = s[0]
            self.global_scale[i] = g[0]
        return changed, self.codes.numel() * 2


class BaseProduct(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, master):
        ctx.master = master
        ctx.trace = current_trace()
        return gemm(activation(x), master.operands())

    @staticmethod
    def backward(ctx, dy):
        # CUDA autograd workers do not inherit Python ContextVars from forward.
        if ctx.trace is not None:
            with trace_launches(ctx.trace):
                return gemm(activation(dy), ctx.master.operands(True)), None
        return gemm(activation(dy), ctx.master.operands(True)), None


def weight_gradient(x, dy):
    """Independent NVFP4 dW = dy.T @ x; batch entries are distinct experts."""
    if x.ndim != 3 or dy.ndim != 3 or x.shape[:2] != dy.shape[:2]:
        raise ValueError(
            "expected activations and output gradients with common expert/token axes"
        )
    if not x.is_cuda or dy.device != x.device or x.size(-1) % 8:
        raise ValueError(
            "expected CUDA tensors on one device and input width divisible by eight"
        )
    if x.size(1) == 0:
        return x.new_zeros((x.size(0), dy.size(2), x.size(2)), dtype=torch.bfloat16)
    pad = (-x.size(1)) % 64

    def operand(tensor):
        return activation(torch.nn.functional.pad(tensor.transpose(1, 2), (0, pad)))

    return gemm(operand(dy), operand(x))

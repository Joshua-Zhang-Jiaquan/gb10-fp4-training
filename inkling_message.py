"""Fused FP32 output mixing for Inkling's message gates."""

import ctypes
from functools import cache, wraps
from pathlib import Path

import torch
import triton
import triton.language as tl
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopMessageGate,
)
from triton.language.extra.cuda import libdevice

from inkling_gate_rows import GateInverse, paired_rows


@triton.jit
def _mix(
    F,
    G,
    H,
    M,
    Dy,
    Y,
    Df,
    Dg,
    Dh,
    Dm,
    N,
    Backward: tl.constexpr,
    TanhGrad: tl.constexpr,
    Block: tl.constexpr,
):
    i = tl.program_id(0) * Block + tl.arange(0, Block)
    mask = i < N
    f = tl.load(F + i, mask, 0)
    g = tl.load(G + i, mask, 0)
    h = tl.load(H + i, mask, 0)
    m = tl.load(M + i, mask, 0)
    if Backward:
        dy = tl.load(Dy + i, mask, 0)
        df, dg = -(dy * h), dy * m
        if TanhGrad:
            df *= tl.fma(-f, f, 1.0)
            dg *= tl.fma(-g, g, 1.0)
        tl.store(Df + i, df, mask)
        tl.store(Dg + i, dg, mask)
        tl.store(Dh + i, dy * (1.0 - f), mask)
        tl.store(Dm + i, dy * g, mask)
    else:
        tl.store(Y + i, (1.0 - f) * h + g * m, mask)


class GateMix(torch.autograd.Function):
    @staticmethod
    def forward(ctx, forget, gain, hidden, message, tanh_grad=False):
        ctx.tanh_grad = tanh_grad
        if tanh_grad:
            forget, gain = forget.tanh(), gain.tanh()
        inputs = tuple(x.contiguous() for x in (forget, gain, hidden, message))
        ctx.save_for_backward(*inputs)
        out = torch.empty_like(inputs[0])
        n = out.numel()
        with torch.cuda.device(out.device):
            _mix[(triton.cdiv(n, 512),)](
                *inputs,
                None,
                out,
                None,
                None,
                None,
                None,
                n,
                False,
                tanh_grad,
                512,
                enable_fp_fusion=False,
            )
        return out

    @staticmethod
    def backward(ctx, dy):
        inputs = ctx.saved_tensors
        grads = tuple(torch.empty_like(x) for x in inputs)
        n = dy.numel()
        with torch.cuda.device(dy.device):
            _mix[(triton.cdiv(n, 512),)](
                *inputs,
                dy.contiguous(),
                None,
                *grads,
                n,
                True,
                ctx.tanh_grad,
                512,
                enable_fp_fusion=False,
            )
        return (*grads, None)[: len(ctx.needs_input_grad)]


@triton.jit
def _strided_mix(
    F,
    G,
    H,
    M,
    Dy,
    Y,
    Df,
    Dg,
    Dh,
    Dm,
    Tokens: tl.constexpr,
    Width: tl.constexpr,
    HS: tl.constexpr,
    MS: tl.constexpr,
    DS: tl.constexpr,
    Backward: tl.constexpr,
    Block: tl.constexpr,
    ProjectedOnly: tl.constexpr = False,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * Block + tl.arange(0, Block)
    valid = col < Width
    flat = row.to(tl.int64) * Width + col
    batch, token = row // Tokens, row % Tokens
    forget = libdevice.tanh(tl.load(F + flat, valid, 0))
    gain = libdevice.tanh(tl.load(G + flat, valid, 0))
    hidden = tl.load(H + batch * HS[0] + token * HS[1] + col * HS[2], valid, 0)
    message = tl.load(M + batch * MS[0] + token * MS[1] + col * MS[2], valid, 0)
    if Backward:
        dy = tl.load(Dy + batch * DS[0] + token * DS[1] + col * DS[2], valid, 0)
        tl.store(Df + flat, -(dy * hidden) * tl.fma(-forget, forget, 1.0), valid)
        tl.store(Dg + flat, (dy * message) * tl.fma(-gain, gain, 1.0), valid)
        if not ProjectedOnly:
            tl.store(Dh + flat, dy * (1.0 - forget), valid)
            tl.store(Dm + flat, dy * gain, valid)
    else:
        tl.store(Y + flat, (1.0 - forget) * hidden + gain * message, valid)


def strided_mix(forget, gain, hidden, message, dy=None):
    forget, gain = forget.contiguous(), gain.contiguous()
    b, t, w = hidden.shape
    backward = dy is not None
    out = None if backward else torch.empty_like(forget)
    grads = (
        tuple(torch.empty_like(forget) for _ in range(4)) if backward else (None,) * 4
    )
    with torch.cuda.device(hidden.device):
        _strided_mix[(b * t, triton.cdiv(w, 512))](
            forget,
            gain,
            hidden,
            message,
            dy,
            out,
            *grads,
            t,
            w,
            hidden.stride(),
            message.stride(),
            dy.stride() if backward else (0, 0, 0),
            backward,
            512,
            enable_fp_fusion=False,
        )
    return grads if backward else out


class StridedGateMix(torch.autograd.Function):
    """Recompute tanh from the frozen branch outputs while reading original state strides."""

    @staticmethod
    def forward(ctx, forget, gain, hidden, message):
        forget, gain = forget.contiguous(), gain.contiguous()
        ctx.save_for_backward(forget, gain, hidden, message)
        return strided_mix(forget, gain, hidden, message)

    @staticmethod
    def backward(ctx, dy):
        return strided_mix(*ctx.saved_tensors, dy)


class RematerializedGateMix(torch.autograd.Function):
    """Retain the narrow gate input and regenerate both frozen FP32 projections."""

    @staticmethod
    def forward(ctx, low, wf, wg, hidden, message):
        ctx.save_for_backward(low, wf, wg, hidden, message)
        return strided_mix(
            torch.nn.functional.linear(low, wf),
            torch.nn.functional.linear(low, wg),
            hidden,
            message,
        )

    @staticmethod
    def backward(ctx, dy):
        low, wf, wg, h, m = ctx.saved_tensors
        df, dg, dh, dm = strided_mix(
            torch.nn.functional.linear(low, wf),
            torch.nn.functional.linear(low, wg),
            h,
            m,
            dy,
        )
        dl = (df.flatten(0, 1) @ wf) + (dg.flatten(0, 1) @ wg)
        return dl.view_as(low), None, None, dh, dm


class WholeGate(torch.autograd.Function):
    """Compute frozen projections with cuBLAS and combine the three input-gradient terms."""

    @staticmethod
    def forward(ctx, h, m, down, wf, wg, eps, remat):
        b, t, w = h.shape
        states = h.new_empty((b, t, 2 * w), dtype=down.dtype)
        hi, mi = (h.new_empty((b, t, 1)) for _ in range(2))
        paired_rows(h, m, hi, mi, states, eps)
        low = torch.nn.functional.linear(states, down).float()
        f, g = torch.nn.functional.linear(low, wf), torch.nn.functional.linear(low, wg)
        ctx.remat = remat
        ctx.save_for_backward(
            h, m, hi, mi, down, wf, wg, low if remat else f, None if remat else g
        )
        return strided_mix(f, g, h, m)

    @staticmethod
    def backward(ctx, dy):
        h, m, hi, mi, down, wf, wg, first, g = ctx.saved_tensors
        f = torch.nn.functional.linear(first, wf) if ctx.remat else first
        if ctx.remat:
            g = torch.nn.functional.linear(first, wg)
        b, t, w = h.shape
        df, dg = torch.empty_like(f), torch.empty_like(g)
        with torch.cuda.device(h.device):
            _strided_mix[(b * t, triton.cdiv(w, 512))](
                f,
                g,
                h,
                m,
                dy,
                None,
                df,
                dg,
                None,
                None,
                t,
                w,
                h.stride(),
                m.stride(),
                dy.stride(),
                True,
                512,
                True,
                enable_fp_fusion=False,
            )
        dl = (df.flatten(0, 1) @ wf) + (dg.flatten(0, 1) @ wg)
        ds = (dl.to(down.dtype) @ down).view(b, t, 2 * w)
        dh, dm = paired_rows(h, m, hi, mi, ds, 0.0, f, g, dy)
        return dh, dm, None, None, None, None, None


@triton.jit
def _join_norm(
    H,
    M,
    Hi,
    Mi,
    Out,
    T: tl.constexpr,
    W: tl.constexpr,
    HS: tl.constexpr,
    MS: tl.constexpr,
    B: tl.constexpr,
):
    row = tl.program_id(0)
    c = tl.program_id(1) * B + tl.arange(0, B)
    batch, token = row // T, row % T
    h = tl.load(H + batch * HS[0] + token * HS[1] + c * HS[2], c < W, 0)
    m = tl.load(M + batch * MS[0] + token * MS[1] + c * MS[2], c < W, 0)
    tl.store(Out + row * W * 2 + c, h * tl.load(Hi + row), c < W)
    tl.store(Out + row * W * 2 + W + c, m * tl.load(Mi + row), c < W)


@cache
def gate_apply_kernel():
    fn = ctypes.CDLL(
        str(Path(__file__).parent / "build/libinkling_ordered_rms.so")
    ).inkling_gate_apply_dx
    fn.argtypes = (
        [ctypes.c_void_p] * 9
        + [ctypes.c_int] * 4
        + [ctypes.c_int64] * 6
        + [ctypes.c_void_p]
    )
    fn.restype = ctypes.c_int
    return fn


def native_join_backward(h, m, hi, mi, dy):
    batch, tokens, width = h.shape
    dy = dy.contiguous()
    dh, dm = (torch.empty(h.shape, device=h.device, dtype=h.dtype) for _ in range(2))
    dhi, dmi = torch.empty_like(hi), torch.empty_like(mi)
    buffers = (h, m, dy, hi, mi, dh, dm, dhi, dmi)
    with torch.cuda.device(h.device):
        stream = torch.cuda.current_stream()
        rc = gate_apply_kernel()(
            *(t.data_ptr() for t in buffers),
            batch * tokens,
            tokens,
            width,
            dy.dtype == torch.bfloat16,
            *h.stride(),
            *m.stride(),
            stream.cuda_stream,
        )
        if rc:
            raise RuntimeError(f"ordered gate derivative returned CUDA status {rc}")
        for t in buffers:
            t.record_stream(stream)
    return dh, dm, dhi, dmi, None, None


class JoinNormalized(torch.autograd.Function):
    """Apply each FP32 inverse and write the two halves in the projection dtype."""

    @staticmethod
    def forward(ctx, h, m, hi, mi, dtype, native, prepared=None):
        ctx.native = native
        if prepared is not None:
            ctx.save_for_backward(h, m, hi, mi)
            return prepared
        b, t, w = h.shape
        out = torch.empty((b, t, 2 * w), dtype=dtype, device=h.device)
        hi, mi = hi.contiguous(), mi.contiguous()
        ctx.save_for_backward(h, m, hi, mi)
        with torch.cuda.device(h.device):
            _join_norm[(b * t, triton.cdiv(w, 256))](
                h,
                m,
                hi,
                mi,
                out,
                t,
                w,
                h.stride(),
                m.stride(),
                256,
                enable_fp_fusion=False,
            )
        return out

    @staticmethod
    def backward(ctx, dy):
        h, m, hi, mi = ctx.saved_tensors
        if ctx.native:
            grads = native_join_backward(h, m, hi, mi, dy)
            return (*grads, None)[: len(ctx.needs_input_grad)]
        dh, dm = dy.float().chunk(2, -1)
        return (
            dh * hi,
            dm * mi,
            (dh * h).sum(-1, keepdim=True),
            (dm * m).sum(-1, keepdim=True),
            None,
            None,
        )


def gate_inverse(x, eps, optimized=False):
    if optimized and x.stride(-1) == 1:
        return GateInverse.apply(x, eps)
    if x.is_contiguous():
        from inkling_rms import OrderedInverseRMS

        return OrderedInverseRMS.apply(x, eps)
    return torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)


def gate_norm(norm, x, edges):
    if not edges or x.stride(-1) != 1:
        return norm(x)
    from inkling_rms import OrderedApply, OrderedInverseRMS

    x = x.contiguous()
    inverse = OrderedInverseRMS.apply(x, norm.eps, True)
    return OrderedApply.apply(x, inverse, None, x.dtype)


def wrapped(module, mode):
    original = module.forward

    @wraps(original)
    def forward(hidden_states, message):
        selected = mode
        if mode in (
            "gate-edges",
            "branch-remat",
            "gate-remat",
            "whole-gate",
            "whole-remat",
            "paired-forward",
        ) and (not module.training or not torch.is_grad_enabled()):
            selected = "native-joined"
        h = hidden_states.size(-1)
        if (
            not hidden_states.is_cuda
            or message.shape != hidden_states.shape
            or h % 128
            or h > 4096
            or hidden_states.numel() // h < 16
            or hidden_states.numel() >= 1 << 28
        ):
            return original(hidden_states, message)
        hidden, message = hidden_states.float(), message.float()
        if selected in ("whole-gate", "whole-remat"):
            down, wf, wg = (
                proj.weight
                for proj in (
                    module.down_proj,
                    module.forget_gate_proj,
                    module.message_gate_proj,
                )
            )
            if (
                hidden.ndim == 3
                and hidden.stride(-1) == message.stride(-1) == 1
                and down.dtype in (torch.bfloat16, torch.float32)
                and wf.dtype == wg.dtype == torch.float32
                and not any(x.requires_grad for x in (down, wf, wg))
                and all(
                    p.bias is None
                    for p in (
                        module.down_proj,
                        module.forget_gate_proj,
                        module.message_gate_proj,
                    )
                )
            ):
                return WholeGate.apply(
                    hidden,
                    message,
                    down,
                    wf,
                    wg,
                    module.norm.eps,
                    selected == "whole-remat",
                )
            selected = "native-joined"
        edges = selected == "edges"
        dtype = module.down_proj.weight.dtype
        if (
            selected == "paired-forward"
            and hidden.ndim == 3
            and hidden.stride(-1) == message.stride(-1) == 1
            and dtype in (torch.float32, torch.bfloat16)
        ):
            b, t, w = hidden.shape
            prepared = hidden.new_empty((b, t, 2 * w), dtype=dtype)
            hi, mi = (hidden.new_empty((b, t, 1)) for _ in range(2))
            paired_rows(hidden, message, hi, mi, prepared, module.norm.eps)
            hi = GateInverse.apply(hidden, module.norm.eps, hi)
            mi = GateInverse.apply(message, module.norm.eps, mi)
            states = JoinNormalized.apply(
                hidden, message, hi, mi, dtype, True, prepared
            )
        elif (
            selected
            in (
                "joined",
                "native-joined",
                "gate-edges",
                "branch-remat",
                "gate-remat",
                "paired-forward",
            )
            and hidden.ndim == 3
            and dtype in (torch.float32, torch.bfloat16)
        ):
            states = JoinNormalized.apply(
                hidden,
                message,
                gate_inverse(
                    hidden, module.norm.eps, selected in ("gate-edges", "gate-remat")
                ),
                gate_inverse(
                    message, module.norm.eps, selected in ("gate-edges", "gate-remat")
                ),
                dtype,
                selected != "joined",
            )
        else:
            states = torch.cat(
                (
                    gate_norm(module.norm, hidden, edges),
                    gate_norm(module.norm, message, edges),
                ),
                -1,
            ).to(dtype)
        low = module.down_proj(states).float()
        if selected in ("branch-remat", "gate-remat") and hidden.ndim == 3:
            wf, wg = module.forget_gate_proj.weight, module.message_gate_proj.weight
            if (
                wf.dtype == wg.dtype == torch.float32
                and not wf.requires_grad
                and not wg.requires_grad
                and module.forget_gate_proj.bias is None
                and module.message_gate_proj.bias is None
            ):
                return RematerializedGateMix.apply(low, wf, wg, hidden, message)
        forget, gain = module.forget_gate_proj(low), module.message_gate_proj(low)
        if (
            selected
            in (
                "strided",
                "joined",
                "native-joined",
                "gate-edges",
                "branch-remat",
                "gate-remat",
                "paired-forward",
            )
            and hidden.ndim == 3
            and forget.dtype == gain.dtype == torch.float32
        ):
            return StridedGateMix.apply(forget, gain, hidden, message)
        if (
            selected in ("edges", "derivative")
            and forget.dtype == gain.dtype == torch.float32
        ):
            return GateMix.apply(forget, gain, hidden, message, True)
        forget, gain = forget.tanh(), gain.tanh()
        if forget.dtype != torch.float32 or gain.dtype != torch.float32:
            return (1 - forget) * hidden + gain * message
        return GateMix.apply(forget, gain, hidden, message)

    return forward


def set_message_mix(model, enabled):
    for module in model.modules():
        if isinstance(module, Inkling2LoopMessageGate):
            if hasattr(module, "_mix_original"):
                module.forward = module._mix_original
                del module._mix_original
            if enabled:
                module._mix_original = module.forward
                module.forward = wrapped(module, enabled)
    model.message_mix = enabled

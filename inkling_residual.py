"""Normalize the completed and partial residual states in their original storage."""

import ctypes
from functools import cache, wraps
from pathlib import Path
from weakref import ref

import torch
import triton
import triton.language as tl
from transformers.models.inkling2_loop import modeling_inkling2_loop as inkling


@cache
def residual_library():
    return ctypes.CDLL(str(Path(__file__).parent / "build/libinkling_residual.so"))


@cache
def kernel(block):
    library = residual_library()
    fn = library.inkling_joined_rms_block if block else library.inkling_joined_rms
    fn.argtypes = (
        [ctypes.c_void_p] * 7
        + [ctypes.c_int] * 3
        + [ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    )
    fn.restype = ctypes.c_int
    return fn


@cache
def mixed_norm_kernel():
    fn = residual_library().inkling_mix_norm_dx
    fn.argtypes = [ctypes.c_void_p] * 9 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
    fn.restype = ctypes.c_int
    return fn


def mixed_norm_dx(blocks, partial, dy, query, probs, ds, inverse):
    db, dp = torch.empty_like(blocks), torch.empty_like(partial)
    operands = (
        blocks,
        partial,
        db,
        dp,
        dy.contiguous(),
        query.contiguous(),
        probs,
        ds.contiguous(),
        inverse,
    )
    with torch.cuda.device(partial.device):
        stream = torch.cuda.current_stream()
        rc = mixed_norm_kernel()(
            *(v.data_ptr() for v in operands),
            inverse.numel(),
            blocks.size(-2),
            query.size(0),
            blocks.dtype == torch.bfloat16,
            partial.dtype == torch.bfloat16,
            stream.cuda_stream,
        )
        if rc:
            raise RuntimeError(f"fused residual gradient returned CUDA status {rc}")
        for v in operands:
            v.record_stream(stream)
    return db, dp


def launch(blocks, partial, db, dp, dy, y, inverse, eps, block=False):
    operands = (blocks, partial, db, dp, dy, y, inverse)
    with torch.cuda.device(partial.device):
        stream = torch.cuda.current_stream()
        rc = kernel(block)(
            *(v.data_ptr() if v is not None else None for v in operands),
            inverse.numel(),
            blocks.size(-2),
            partial.size(-1),
            eps,
            blocks.dtype == torch.bfloat16,
            partial.dtype == torch.bfloat16,
            stream.cuda_stream,
        )
        if rc:
            raise RuntimeError(f"joined residual RMS returned CUDA status {rc}")
        for v in operands:
            if v is not None:
                v.record_stream(stream)


def validate_sources(blocks, partial):
    if (
        partial.ndim < 1
        or blocks.ndim != partial.ndim + 1
        or blocks.shape[:-2] != partial.shape[:-1]
        or blocks.size(-1) != partial.size(-1)
        or not partial.is_cuda
        or blocks.device != partial.device
        or partial.dtype not in (torch.bfloat16, torch.float32)
        or blocks.dtype not in (torch.bfloat16, torch.float32)
    ):
        raise ValueError("expected matching CUDA BF16/FP32 residual states")
    h = partial.size(-1)
    elements = (blocks.size(-2) + 1) * partial.numel()
    if not 0 < h <= 4096 or h % 128 or elements >= 1 << 29 or elements // h < 16:
        raise ValueError("unsupported residual row count or width")


class JoinedNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, blocks, partial, eps):
        blocks, partial, y, inverse = normalized(blocks, partial, eps)
        ctx.save_for_backward(blocks, partial, inverse)
        return y

    @staticmethod
    def backward(ctx, dy):
        blocks, partial, inverse = ctx.saved_tensors
        db, dp = torch.empty_like(blocks), torch.empty_like(partial)
        launch(blocks, partial, db, dp, dy.contiguous(), None, inverse, 0.0)
        return db, dp, None


@triton.jit
def _restore(B, P, Inv, Y, States: tl.constexpr, H: tl.constexpr, Block: tl.constexpr):
    row = tl.program_id(0)
    token = row // (States + 1)
    slot = row % (States + 1)
    col = tl.arange(0, Block)
    if slot == States:
        x = tl.load(P + token * H + col, col < H, 0).to(tl.float32)
    else:
        x = tl.load(B + (token * States + slot) * H + col, col < H, 0).to(tl.float32)
    tl.store(Y + row * H + col, x.to(tl.float32) * tl.load(Inv + row), col < H)


@triton.jit
def _mix_dx(
    Dy,
    Query,
    Prob,
    Ds,
    Out,
    Q: tl.constexpr,
    S: tl.constexpr,
    H: tl.constexpr,
    Block: tl.constexpr,
):
    row = tl.program_id(0)
    token, slot = row // S, row % S
    col = tl.program_id(1) * Block + tl.arange(0, Block)
    value = tl.full((Block,), 0, tl.float32)
    key = tl.full((Block,), 0, tl.float32)
    for q in tl.static_range(Q):
        p = tl.load(Prob + (token * Q + q) * S + slot)
        dscore = tl.load(Ds + (token * Q + q) * S + slot)
        d = tl.load(Dy + (token * Q + q) * H + col, col < H, 0)
        query = tl.load(Query + q * H + col, col < H, 0)
        value = tl.fma(d, p, value)
        key = tl.fma(query, dscore, key)
    tl.store(Out + row * H + col, value + key, col < H)


class ResidualAttention(torch.autograd.Function):
    """Retain the small probabilities and restore normalized states for dP."""

    @staticmethod
    def forward(ctx, blocks, partial, query, eps, mode="remat", shared=None):
        h = partial.size(-1)
        if (
            query.ndim != 2
            or query.size(1) != h
            or query.requires_grad
            or query.dtype != torch.float32
            or query.device != partial.device
        ):
            raise ValueError("expected frozen FP32 queries on the residual device")
        blocks, partial, states, inverse = (
            shared
            if shared is not None
            else normalized(blocks, partial, eps, mode in ("block", "direct"))
        )
        q = query.expand(*partial.shape[:-1], -1, -1)
        probs = (torch.matmul(q, states.mT) * (h**-0.5)).softmax(-1)
        ctx.save_for_backward(
            blocks,
            partial,
            query,
            inverse,
            probs,
            states if shared is not None else None,
        )
        ctx.mode = mode
        return torch.matmul(probs, states)

    @staticmethod
    def backward(ctx, dy):
        blocks, partial, query, inverse, probs, states = ctx.saved_tensors
        h = partial.size(-1)
        if states is None:
            states = partial.new_empty((*inverse.shape, h), dtype=torch.float32)
            with torch.cuda.device(partial.device):
                _restore[(inverse.numel(),)](
                    blocks,
                    partial,
                    inverse,
                    states,
                    blocks.size(-2),
                    h,
                    triton.next_power_of_2(h),
                )
        dprob = torch.matmul(dy, states.mT)
        ds = torch.ops.aten._softmax_backward_data(dprob, probs, -1, torch.float32) * (
            h**-0.5
        )
        if ctx.mode == "direct" and h == 2304 and 1 <= query.size(0) <= 4:
            db, dp = mixed_norm_dx(blocks, partial, dy, query, probs, ds, inverse)
            return (db, dp, None, None, None, None)[: len(ctx.needs_input_grad)]
        if ctx.mode != "remat":
            dstates = torch.empty_like(states)
            with torch.cuda.device(partial.device):
                _mix_dx[(inverse.numel(), triton.cdiv(h, 256))](
                    dy.contiguous(),
                    query.contiguous(),
                    probs,
                    ds.contiguous(),
                    dstates,
                    query.size(0),
                    inverse.size(-1),
                    h,
                    256,
                )
        else:
            q = query.expand(*partial.shape[:-1], -1, -1)
            dstates = torch.matmul(probs.mT, dy) + torch.matmul(q.mT, ds).mT
        db, dp = torch.empty_like(blocks), torch.empty_like(partial)
        launch(
            blocks,
            partial,
            db,
            dp,
            dstates.contiguous(),
            None,
            inverse,
            0.0,
            ctx.mode in ("block", "direct"),
        )
        return (db, dp, None, None, None, None)[: len(ctx.needs_input_grad)]


def normalized(blocks, partial, eps, block=False):
    validate_sources(blocks, partial)
    b, p = blocks.contiguous(), partial.contiguous()
    states = p.new_empty(
        (*p.shape[:-1], b.size(-2) + 1, p.size(-1)), dtype=torch.float32
    )
    inverse = states.new_empty(states.shape[:-1])
    launch(b, p, None, None, None, states, inverse, eps, block)
    return b, p, states, inverse


def shared_message_state(blocks, partial, eps, index, layers, entry):
    """Keep one pass's normalized message source; retain separate autograd consumers."""
    key = (blocks._version, partial._version, eps)
    stream = torch.cuda.current_stream(partial.device)
    if (
        index == 0
        or entry is None
        or entry[0]() is not blocks
        or entry[1]() is not partial
        or entry[2] != key
    ):
        shared = normalized(blocks.detach(), partial.detach(), eps)
        entry = (ref(blocks), ref(partial), key, shared, stream, stream.record_event())
    else:
        shared = entry[3]
        if stream != entry[4]:
            stream.wait_event(entry[5])
            for tensor in shared:
                tensor.record_stream(stream)
    return shared, entry if index + 1 < layers else None


def wrapped(module, mode):
    original = module.forward
    message = isinstance(module, inkling.Inkling2LoopMessageAttentionResidual)
    cache_entry = None

    @wraps(original)
    def forward(block_states, partial_block_states, *args, **kwargs):
        nonlocal cache_entry
        b, p = block_states, partial_block_states
        h = p.size(-1)
        rows = (b.size(-2) + 1) * p.numel() // max(h, 1)
        if (
            not p.is_cuda
            or b.device != p.device
            or not 0 < h <= 4096
            or h % 128
            or rows < 16
            or rows * h >= 1 << 29
            or p.dtype not in (torch.bfloat16, torch.float32)
            or b.dtype not in (torch.bfloat16, torch.float32)
        ):
            return original(b, p, *args, **kwargs)
        query = module.query
        if message:
            index = args[0] if args else kwargs["loop_layer_idx"]
            layers = query.size(0)
            query = query[index]
        query = query.float().reshape(-1, h)
        if (
            mode in ("remat", "mix", "block", "reuse", "direct")
            and not query.requires_grad
            and module.config._attn_implementation in (None, "eager")
        ):
            shared = None
            if (
                mode == "reuse"
                and message
                and module.training
                and torch.is_grad_enabled()
                and not (b.is_inference() or p.is_inference())
            ):
                shared, cache_entry = shared_message_state(
                    b, p, module.norm.eps, index, layers, cache_entry
                )
            result = (
                ResidualAttention.apply(
                    b,
                    p,
                    query,
                    module.norm.eps,
                    mode,
                    shared,
                )
                .transpose(1, 2)
                .contiguous()
            )
        else:
            states = JoinedNorm.apply(b, p, module.norm.eps)
            query = query.expand(*p.shape[:-1], -1, -1)
            attention = inkling.ALL_ATTENTION_FUNCTIONS.get_interface(
                module.config._attn_implementation, inkling.eager_attention_forward
            )
            result, _ = attention(module, query, states, states, None, scaling=h**-0.5)
        result = result.transpose(1, 2)
        return result if message else result.unbind(-2)

    return forward


def set_joined_residual(model, enabled):
    for module in model.modules():
        if isinstance(
            module,
            (
                inkling.Inkling2LoopBlockAttentionResidual,
                inkling.Inkling2LoopMessageAttentionResidual,
            ),
        ):
            if hasattr(module, "_joined_original"):
                module.forward = module._joined_original
                del module._joined_original
            if enabled:
                module._joined_original = module.forward
                module.forward = wrapped(module, enabled)
    model.joined_residual = enabled

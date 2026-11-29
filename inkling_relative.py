"""Relative bias for Inkling's consecutive key positions, including cached offsets."""

from contextlib import contextmanager
from contextvars import ContextVar
from types import MethodType
from typing import NamedTuple
from weakref import ref

import torch
import triton
import triton.language as tl

_uncached_length = ContextVar("inkling_uncached_length", default=None)


@contextmanager
def uncached_training_positions(length):
    # The trainer calls the pinned text model with use_cache=False and no offsets.
    token = _uncached_length.set(length)
    try:
        yield
    finally:
        _uncached_length.reset(token)


@triton.jit
def _reverse_rows(
    source,
    first_distance,
    dest,
    heads: tl.constexpr,
    queries: tl.constexpr,
    source_cols: tl.constexpr,
    dest_cols: tl.constexpr,
    src_b: tl.constexpr,
    src_h: tl.constexpr,
    src_q: tl.constexpr,
    src_k: tl.constexpr,
    distance_stride: tl.constexpr,
    query_major: tl.constexpr,
    block: tl.constexpr,
):
    row = tl.program_id(0)
    q = row % queries
    h = row // queries % heads
    b = row // (queries * heads)
    col = tl.program_id(1) * block + tl.arange(0, block)
    index = tl.load(first_distance + q * distance_stride) - col
    values = tl.load(
        source + b * src_b + h * src_h + q * src_q + index * src_k,
        (col < dest_cols) & (index >= 0) & (index < source_cols),
        other=0,
    )
    dst_row = (b * queries + q) * heads + h if query_major else row
    tl.store(dest + dst_row * dest_cols + col, values, col < dest_cols)


def reverse_rows(source, distance, columns, query_major=False):
    batch, heads, queries, width = source.shape
    if query_major:
        out = source.new_empty((batch, queries, heads, columns)).transpose(1, 2)
    else:
        out = source.new_empty((batch, heads, queries, columns))
    with torch.cuda.device(source.device):
        _reverse_rows[(batch * heads * queries, triton.cdiv(columns, 256))](
            source,
            distance,
            out,
            heads,
            queries,
            width,
            columns,
            *source.stride(),
            distance.stride(0),
            query_major,
            256,
        )
    return out


class RelativeBias(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, distance, query_major=False):
        # get_relative_distance computes q_position - (first_key + column).
        # For each query this is a reversal followed by clipping on both ends.
        if (
            logits.ndim != 4
            or distance.ndim != 2
            or logits.size(2) != distance.size(0)
            or distance.size(1) == 0
            or logits.numel() == 0
            or not logits.is_cuda
            or distance.device != logits.device
            or distance.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError(
                "expected CUDA scores [B,H,Q,E] and consecutive-position distances [Q,K]"
            )
        ctx.save_for_backward(distance)
        ctx.extent = logits.size(-1)
        ctx.query_major = query_major
        return reverse_rows(logits, distance, distance.size(-1))

    @staticmethod
    def backward(ctx, dy):
        (distance,) = ctx.saved_tensors
        # Each valid distance has exactly one contributing key.
        dx = reverse_rows(dy, distance, ctx.extent, ctx.query_major)
        return (dx, None, None)[: len(ctx.needs_input_grad)]


class DeferredRelativeBias(NamedTuple):
    logits: torch.Tensor
    distance: torch.Tensor

    def materialize(self):
        return RelativeBias.apply(self.logits, self.distance, True)


def relative_forward(self, hidden_states, relative_distance, position_ids):
    states = self.linear(hidden_states).view(
        *hidden_states.shape[:-1], self.num_heads, -1
    )
    states = self.norm(states, position_ids)
    bank = self.proj
    mode = self._relative_mode
    if (
        mode == "trim"
        and self.training
        and relative_distance.size(0) >= 64
        and relative_distance.size(1) < bank.size(-1)
        and not relative_distance.is_inference()
    ):
        length = _uncached_length.get()
        if length is not None and relative_distance.shape == (length, length):
            # get_relative_distance without a cache gives d[q,k] = q - k.
            bank = bank[..., : triton.cdiv(length, 64) * 64]
        elif not torch.cuda.is_current_stream_capturing():
            bank = bank[..., : self._relative_width(relative_distance, bank.size(-1))]
    logits = (states @ bank).transpose(1, 2)
    if (
        getattr(self, "_defer_sink_bias", False)
        and mode in ("layout", "trim")
        and self.training
        and torch.is_grad_enabled()
        and logits.is_cuda
        and logits.dtype == torch.bfloat16
        and logits.size(-1) == 512
        and relative_distance.size(-1) == 512
        and relative_distance.dtype == torch.long
    ):
        return DeferredRelativeBias(logits, relative_distance)
    return RelativeBias.apply(logits, relative_distance, mode in ("layout", "trim"))


def set_relative_bias(model, enabled):
    # The backbone makes one distance matrix per attention type per forward.
    cache = {}

    def width(distance, extent):
        key = id(distance)
        rec = cache.get(key)
        if rec is None or rec[0]() is not distance or rec[1] != distance._version:
            if len(cache) >= 4:
                cache.clear()
            maximum = max(1, int(distance[:, 0].max()) + 1)
            rec = (ref(distance), distance._version, triton.cdiv(maximum, 64) * 64)
            cache[key] = rec
        return min(extent, rec[2])

    for layer in model.model.layers:
        module = layer.self_attn.relative_position_bias
        if enabled:
            module._relative_mode = enabled
            module._relative_width = width
        if enabled and not hasattr(module, "_relative_original_forward"):
            module._relative_original_forward = module.forward
            module.forward = MethodType(relative_forward, module)
        elif not enabled and hasattr(module, "_relative_original_forward"):
            module.forward = module._relative_original_forward
            del module._relative_original_forward
            del module._relative_mode, module._relative_width
    model.fast_relative_bias = enabled

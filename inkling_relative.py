"""Relative bias for Inkling's consecutive key positions, including cached offsets."""

from types import MethodType

import torch
import triton
import triton.language as tl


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
    tl.store(dest + row * dest_cols + col, values, col < dest_cols)


def reverse_rows(source, distance, columns):
    batch, heads, queries, width = source.shape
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
            256,
        )
    return out


class RelativeBias(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, distance):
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
        return reverse_rows(logits, distance, distance.size(-1))

    @staticmethod
    def backward(ctx, dy):
        (distance,) = ctx.saved_tensors
        # Each valid distance has exactly one contributing key.
        return reverse_rows(dy, distance, ctx.extent), None


def relative_forward(self, hidden_states, relative_distance, position_ids):
    states = self.linear(hidden_states).view(
        *hidden_states.shape[:-1], self.num_heads, -1
    )
    states = self.norm(states, position_ids)
    logits = (states @ self.proj).transpose(1, 2)
    return RelativeBias.apply(logits, relative_distance)


def set_relative_bias(model, enabled):
    for layer in model.model.layers:
        module = layer.self_attn.relative_position_bias
        if enabled and not hasattr(module, "_relative_original_forward"):
            module._relative_original_forward = module.forward
            module.forward = MethodType(relative_forward, module)
        elif not enabled and hasattr(module, "_relative_original_forward"):
            module.forward = module._relative_original_forward
            del module._relative_original_forward
    model.fast_relative_bias = enabled

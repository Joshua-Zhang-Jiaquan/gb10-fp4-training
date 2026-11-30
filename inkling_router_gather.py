"""Specialize the gradient of Inkling's top-k probability gather for unique expert IDs."""

from functools import wraps

import torch
import triton
import triton.language as tl
from torch.nn import functional as F
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopTopKRouter,
)


@triton.jit
def _scatter(
    dy, indices, dx, width: tl.constexpr, top: tl.constexpr, block: tl.constexpr
):
    row = tl.program_id(0)
    c = tl.arange(0, block)
    lane = tl.arange(0, top)
    ids = tl.load(indices + row * top + lane)
    matched = tl.max(tl.where(ids[:, None] == c[None, :], lane[:, None] + 1, 0), axis=0)
    value = tl.load(dy + row * top + matched - 1, matched != 0, 0.0)
    tl.store(dx + row * width + c, value, c < width)


class TopKWeightGather(torch.autograd.Function):
    @staticmethod
    def forward(ctx, scores, indices):
        ctx.save_for_backward(indices)
        ctx.width = scores.shape[1]
        return scores.gather(1, indices)

    @staticmethod
    def backward(ctx, dy):
        (indices,) = ctx.saved_tensors
        dx = dy.new_empty((indices.size(0), ctx.width))
        with torch.cuda.device(dy.device):
            _scatter[(indices.size(0),)](
                dy.contiguous(),
                indices,
                dx,
                ctx.width,
                indices.size(1),
                triton.next_power_of_2(ctx.width),
            )
        return dx, None


def _wrap(module):
    original = module.forward

    @wraps(original)
    def forward(hidden_states):
        if not (
            module.training
            and torch.is_grad_enabled()
            and hidden_states.is_cuda
            and module.top_k == 8
            and 8 <= module.num_experts <= 256
            and hidden_states.numel()
        ):
            return original(hidden_states)
        flat = hidden_states.float().reshape(-1, module.hidden_dim)
        logits = F.linear(flat, module.weight)
        scores = module.score_fn(logits)
        indices = torch.topk(
            scores + module.e_score_correction_bias, module.top_k, dim=-1, sorted=False
        ).indices
        weights = TopKWeightGather.apply(scores, indices.contiguous())
        weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
        return logits, weights * module.routed_scaling_factor, indices

    return forward


def enable_router_gather(model):
    for module in model.modules():
        if isinstance(module, Inkling2LoopTopKRouter):
            module.forward = _wrap(module)

"""Run an isolated full-model benchmark with experimental sliding attention products."""

import argparse
import json
import runpy
import sys
import weakref
from pathlib import Path

import torch
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopSlidingAttention,
)

import inkling_sink
from inkling_causal_probe import TileProduct
from inkling_sink import CompactSinkSoftmax


def benchmark(pattern, trainer_args):
    if trainer_args[:1] != ["bench"]:
        raise ValueError("this experimental entry point supports bench only")
    if pattern == "causal" and "--cuda-graph" in trainer_args:
        raise ValueError(
            "the causal benchmark verifies each new attention mask on the host before dispatch"
        )
    original = inkling_sink.sink_attention
    previous = None
    certificate = False
    version = None
    checked = routed = 0

    def attention(
        module,
        query,
        key,
        value,
        attention_mask,
        scaling,
        dropout=0.0,
        position_bias=None,
        sinks=None,
        **kwargs,
    ):
        nonlocal previous, certificate, version, checked, routed
        shape = (*query.shape[:-1], key.size(-2))
        candidate = (
            isinstance(module, Inkling2LoopSlidingAttention)
            and module.training
            and torch.is_grad_enabled()
            and query.is_cuda
            and query.dtype == key.dtype == value.dtype == torch.bfloat16
            and query.shape[1:] == (24, 512, 128)
            and key.shape[1:] == (8, 512, 128)
            and value.shape == key.shape
            and position_bias is not None
            and position_bias.shape == shape
            and sinks is not None
            and position_bias.dtype == sinks.dtype == query.dtype
            and sinks.shape == (*shape[:-1], 1)
            and dropout == 0
            and attention_mask is not None
            and not attention_mask.requires_grad
            and not kwargs.get("output_attentions", False)
            and not getattr(module.config, "output_attentions", False)
        )
        if candidate and pattern == "causal":
            if (
                previous is None
                or previous() is not attention_mask
                or version != attention_mask._version
            ):
                row, col = torch.triu_indices(512, 512, offset=1, device=query.device)
                certificate = attention_mask.shape[-2:] == (512, 512) and bool(
                    (attention_mask[..., row, col] < -1e30).all()
                )
                previous = weakref.ref(attention_mask)
                version = attention_mask._version
                checked += 1
            candidate = certificate
        if not candidate:
            return original(
                module,
                query,
                key,
                value,
                attention_mask,
                scaling,
                dropout,
                position_bias,
                sinks,
                **kwargs,
            )
        routed += 1
        tile = (64, 64, 64)
        scores = TileProduct.apply(query, key, True, pattern == "causal", tile)
        prob = CompactSinkSoftmax.apply(
            scores, position_bias, attention_mask, sinks, scaling
        )
        ctx = TileProduct.apply(prob, value, False, pattern == "causal", tile)
        return ctx.transpose(1, 2).contiguous(), prob

    inkling_sink.sink_attention = attention
    try:
        sys.argv = [str(Path(__file__).with_name("inkling_train.py")), *trainer_args]
        runpy.run_path(sys.argv[0], run_name="__main__")
    finally:
        inkling_sink.sink_attention = original
    if not routed:
        raise RuntimeError("experimental attention did not execute")
    print(
        json.dumps(
            {
                "pattern": pattern,
                "tile": [64, 64, 64],
                "calls": routed,
                "checked_masks": checked,
            }
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pattern", choices=("dense", "causal"))
    parser.add_argument("trainer_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    benchmark(args.pattern, args.trainer_args)

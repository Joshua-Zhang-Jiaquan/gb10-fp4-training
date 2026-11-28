"""Check independent decoded release tensors and native projection gradients."""

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open
from transformers.core_model_loading import Inkling2LoopDequantizeExperts, Interleave

from inkling_eval import preserve_release_scales
from inkling_weights import DecodedProduct, RowMaster, TokenProduct
from native import trace_launches
from weights import decode


def relative(x, reference):
    return (
        (x - reference).float().norm() / reference.float().norm().clamp_min(1e-30)
    ).item()


def audit(src, layer, expert, field):
    prefix = f"model.llm.layers.{layer}.mlp.experts.{field}"
    keys = [
        prefix + suffix
        for suffix in ("", "_scale", "_amax", "_outer_scale_denominator")
    ]
    available = set(src.keys())
    tensors = {}
    for key in keys:
        if key in available:
            val = src.get_slice(key)
            tensors[key] = (
                val[:] if key.endswith("_denominator") else val[expert : expert + 1]
            ).cuda()
    expected = Inkling2LoopDequantizeExperts().convert(tensors, keys, ["out"])["out"]
    if field == "w13_weight":
        expected = Interleave(dim=1).convert({"w": expected}, ["w"], ["out"])["out"]
    value = tensors[prefix]
    scale = tensors[keys[1]]
    if layer < 20:
        master = RowMaster(1, value.size(1), value.size(2) * 2, value.device)
        if field == "w13_weight":
            value = torch.cat([value[:, i::2] for i in (0, 1)], 1)
            # CUDA cat does not support every float8 dtype on every PyTorch build.
            scale = torch.cat([scale.view(torch.uint8)[:, i::2] for i in (0, 1)], 1)
        master.codes.copy_(value)
        master.scales.copy_(scale.view(torch.uint8))
        master.global_scale.copy_(tensors[keys[2]].float() / tensors[keys[3]].float())
        decoded = decode(*master.operands()).bfloat16()
    else:
        blocks = value.float().unflatten(-1, (-1, 32))
        decoded = (
            (blocks * torch.exp2(scale.float() - 127).unsqueeze(-1))
            .flatten(-2)
            .bfloat16()
        )
        if field == "w13_weight":
            decoded = torch.cat([decoded[:, i::2] for i in (0, 1)], 1)
        master = RowMaster.from_float(decoded)
    torch.testing.assert_close(decoded, expected, rtol=0, atol=0)
    x = torch.randn(
        1, 37, decoded.size(2), device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    dy = torch.randn(1, 37, decoded.size(1), device="cuda", dtype=torch.bfloat16)
    with trace_launches() as records:
        y = TokenProduct.apply(x, master)
        (dx,) = torch.autograd.grad(y, x, dy)
    truth = DecodedProduct.apply(x, master)
    (actual_dx,) = torch.autograd.grad(truth, x, dy)
    forward, backward = relative(y, truth), relative(dx, actual_dx)
    if len(records) != 2 or max(forward, backward) > 0.015:
        raise AssertionError((forward, backward, len(records)))
    return {
        "layer": layer,
        "expert": expert,
        "field": field,
        "decoded_equal_to_transformers": True,
        "forward_rel_l2": forward,
        "input_gradient_rel_l2": backward,
        "forward_vs_release_bf16_rel_l2": relative(
            y, torch.bmm(x, expected.transpose(1, 2))
        ),
        "input_gradient_vs_release_bf16_rel_l2": relative(dx, torch.bmm(dy, expected)),
        "new_weight_rel_l2": relative(decode(*master.operands()), expected),
        "native_trace": [dict(**info, ms=a.elapsed_time(b)) for a, b, info in records],
    }


def scale_precision(src):
    prefix = "model.llm.layers.0.mlp.experts.w2_weight"
    keys = [
        prefix + suffix
        for suffix in ("", "_scale", "_amax", "_outer_scale_denominator")
    ]

    class FirstExpert:
        def get_tensor(self, key):
            return src.get_slice(key)[:1]

    reader = FirstExpert()
    inputs = {k: reader.get_tensor(k).cuda() for k in keys}
    cast = {k: [v.bfloat16()] for k, v in inputs.items()}
    op = Inkling2LoopDequantizeExperts()
    expected = op.convert(inputs, keys, ["out"])["out"]
    rounded = op.convert(cast, keys, ["out"])["out"]
    with preserve_release_scales(reader):
        restored = op.convert(
            cast,
            keys,
            ["out"],
            full_layer_name="model.language_model.layers.0.mlp.experts.down_proj",
        )["out"]
    torch.testing.assert_close(expected, restored, atol=0, rtol=0)
    return {
        "scope": "released physical layer 0 expert 0 down projection",
        "values": expected.numel(),
        "different_after_Transformers_input_cast": (rounded != expected).sum().item(),
        "different_with_source_FP32_scale": (restored != expected).sum().item(),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shard", type=Path, required=True)
    p.add_argument("--layers", nargs="+", type=int, default=[0, 20])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--scale-precision",
        action="store_true",
        help="reproduce the FP32 scale input audit",
    )
    args = p.parse_args()
    torch.manual_seed(520)
    with safe_open(str(args.shard), framework="pt", device="cpu") as src:
        results = (
            scale_precision(src)
            if args.scale_precision
            else [
                audit(src, l, e, f)
                for l in args.layers
                for e in (0, 63, 127)
                for f in ("w13_weight", "w2_weight")
            ]
        )
    args.out.write_text(json.dumps(results, indent=2) + "\n")
    print("verified", args.out)

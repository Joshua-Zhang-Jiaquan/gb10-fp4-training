"""Compare round-boundary scale policies on a released expert and fixed LoRA updates."""

import argparse
import copy
import json
from pathlib import Path

import torch
from safetensors import safe_open

from inkling_weights import RowMaster
from weights import decode


@torch.no_grad()
def run(shard):
    torch.manual_seed(495)
    key = "model.llm.layers.0.mlp.experts.w2_weight"
    with safe_open(str(shard), framework="pt", device="cpu") as f:
        q = f.get_slice(key)[0:1].cuda()
        s = f.get_slice(key + "_scale")[0:1].view(torch.uint8).cuda()
        g = (
            f.get_tensor(key + "_amax")[:1]
            / f.get_tensor(key + "_outer_scale_denominator")
        ).cuda()
    original = RowMaster(1, q.size(1), q.size(2) * 2, "cuda")
    original.codes.copy_(q)
    original.scales.copy_(s)
    original.global_scale.copy_(g)
    w = decode(*original.operands())
    a = torch.randn(1, 16, w.size(2), device="cuda", dtype=torch.bfloat16)
    b = torch.randn(1, w.size(1), 16, device="cuda", dtype=torch.bfloat16)
    base_update = b.float() @ a.float()
    rows = []
    for ratio in (0.001, 0.01):
        scaled_b = (b.float() * (ratio * w.norm() / base_update.norm())).bfloat16()
        target = w + (scaled_b.float() @ a.float())
        for policy in ("refit", "preserve"):
            obj = copy.deepcopy(original)
            changed, _ = obj.merge(
                a, scaled_b, 1, torch.Generator(device="cuda").manual_seed(66), policy
            )
            merged = decode(*obj.operands())
            rows.append(
                {
                    "synthetic_update_to_weight_norm": ratio,
                    "policy": policy,
                    "rel_l2_to_ideal_merge": (
                        (merged - target).norm() / target.norm()
                    ).item(),
                    "changed_weight_fraction": changed.item() / w.numel(),
                    "changed_scale_fraction": (obj.scales != original.scales)
                    .float()
                    .mean()
                    .item(),
                }
            )
    return {
        "fixture": "release layer 0 expert 0 down projection, seeded synthetic rank-16 updates",
        "measurements": rows,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shard", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    report = run(args.shard)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))

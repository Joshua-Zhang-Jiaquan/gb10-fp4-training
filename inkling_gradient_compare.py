"""Compare every trained adapter gradient in one fixed Inkling update."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from inkling_decode_compare import select
from inkling_model import add_adapters, load_packed
from inkling_train import one_update


class GradientOnly:
    """Expose the trainer's optimizer interface without changing parameters."""

    def __init__(self, model):
        self.model = model

    def zero_grad(self, set_to_none):
        self.model.zero_grad(set_to_none=set_to_none)

    def step(self):
        pass


def compare(args):
    torch.use_deterministic_algorithms(True)
    if args.cuda_budget_gib:
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(args.cuda_budget_gib * 2**30 / total)
    model, _ = load_packed(args.model)
    torch.manual_seed(args.seed)
    add_adapters(model)
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    model.train()
    params = {k: p for k, p in model.named_parameters() if p.requires_grad}
    rows = np.load(args.data / "train.npy", mmap_mode="r")
    optimizer = GradientOnly(model)
    reference = {}
    differences = []
    losses = {}
    for grouped in (False, True):
        select(model, grouped, "grouped")
        losses[str(grouped)] = one_update(model, optimizer, rows, 0, 4).item()
        for name, param in params.items():
            if not grouped:
                reference[name] = param.grad.detach().clone()
                continue
            before = reference.pop(name)
            after = param.grad
            count = int((after != before).sum())
            if count:
                diff = after.float() - before.float()
                differences.append(
                    {
                        "name": name,
                        "mismatches": count,
                        "elements": before.numel(),
                        "max_abs": float(diff.abs().max()),
                        "squared_diff": float(diff.square().sum()),
                        "squared_ref": float(before.float().square().sum()),
                    }
                )
    return {
        "seed": args.seed,
        "model": "initial packed, newly initialized rank-16 adapters, no optimizer step",
        "predicted_positions": 2048,
        "losses": losses,
        "trainable_tensors": len(params),
        "total_elements": sum(p.numel() for p in params.values()),
        "mismatched_elements": sum(row["mismatches"] for row in differences),
        "mismatched_tensors": len(differences),
        "details": differences,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "data", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261129)
    parser.add_argument("--cuda-budget-gib", type=float, default=84)
    args = parser.parse_args()
    report = compare(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")

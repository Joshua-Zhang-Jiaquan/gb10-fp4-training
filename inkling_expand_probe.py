"""Compare rank-16 expansion kernels on trained adapter inputs and gradients."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import inkling_tile_epilogue as epilogue
from inkling_eval import load_live_adapters
from inkling_expert_graph import collect_routes
from inkling_model import load_packed


def run(args):
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(2184)
    model, _ = load_packed(args.model)
    load_live_adapters(model, args.model, args.adapters)
    expert = model.model.layers[args.layer].mlp.experts
    ids = torch.tensor(
        np.load(args.data / "train.npy", mmap_mode="r")[:8, :-1],
        device="cuda",
        dtype=torch.long,
    )
    samples = collect_routes(model, expert, ids.split(4))
    del model
    direct = epilogue.expand_active
    records = []

    def compare(middle, weight, owners, source, rows, base=None, factor=1.0, **_):
        slots = (source >= 0).nonzero().flatten()
        assert torch.equal(
            source[slots], torch.arange(rows, device=source.device, dtype=source.dtype)
        )

        def reference():
            selected = (
                weight.mT.index_select(0, owners)
                if base is None
                else weight.index_select(0, owners).mT
            )
            delta = torch.bmm(middle, selected).flatten(0, 1).index_select(0, slots)
            return delta if base is None else base + delta * factor

        expected = reference()

        def alternative(transpose=False, serial=False, bm=32, bn=128):
            return direct(
                middle,
                weight,
                owners,
                source,
                rows,
                base,
                factor,
                transpose=transpose,
                serial=serial,
                bm=bm,
                bn=bn,
            )

        part = {
            "operand": list(weight.shape),
            "stride": list(weight.stride()),
            "base_add": base is not None,
            "elements": expected.numel(),
            "variants": {},
        }
        for label, fn in (
            ("reference", reference),
            ("normal", lambda: alternative(False)),
            ("transposed", lambda: alternative(True)),
            ("serial_8_128", lambda: alternative(serial=True, bm=8)),
            ("serial_16_128", lambda: alternative(serial=True, bm=16)),
            ("serial_32_128", lambda: alternative(serial=True)),
            ("serial_32_256", lambda: alternative(serial=True, bn=256)),
        ):
            result = fn()
            stats = {
                "different": int((result != expected).sum()),
                "max_abs": (result.float() - expected.float()).abs().max().item(),
            }
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            for _ in range(5):
                fn()
            end.record()
            end.synchronize()
            stats["mean_ms"] = start.elapsed_time(end) / 5
            if label == "normal" and stats["different"]:
                row, col = (result != expected).nonzero(as_tuple=True)
                slot = slots[row]
                e = owners[slot // middle.size(1)]
                products = (
                    middle.flatten(0, 1)[slot].float() * weight[e, col].float()
                ).cpu()
                alternatives = {
                    "float64": products.double().sum(-1).float(),
                    "forward": products[:, 0].clone(),
                    "reverse": products[:, -1].clone(),
                }
                for i in range(1, 16):
                    alternatives["forward"] += products[:, i]
                    alternatives["reverse"] += products[:, 15 - i]
                pair = products
                while pair.size(-1) > 1:
                    pair = pair[:, ::2] + pair[:, 1::2]
                alternatives["tree"] = pair.flatten()
                matches = {}
                for method, raw in alternatives.items():
                    rounded = raw.bfloat16().to(expected.device)
                    if base is not None:
                        rounded = base[row, col] + rounded * factor
                    matches[method] = int((expected[row, col] == rounded).sum())
                stats["reference_matches_on_different_elements"] = matches
            part["variants"][label] = stats
        records.append(part)
        return expected

    expert.tiled_adapter = "direct"
    with patch.object(epilogue, "expand_active", compare):
        for x, route, gains in samples:
            x.requires_grad_()
            gains.requires_grad_()
            y = expert(x, route, gains)
            torch.autograd.grad(
                y,
                (x, gains, expert.up.a, expert.up.b, expert.down.a, expert.down.b),
                torch.randn_like(y),
            )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(
            {"layer": args.layer, "route_batches": len(samples), "calls": records},
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "adapters", "data", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--layer", type=int, default=11)
    run(p.parse_args())

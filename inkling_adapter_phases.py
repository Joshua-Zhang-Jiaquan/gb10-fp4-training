"""Measure LoRA primitives at full width using a recorded layer-11 routing histogram."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch

from inkling_grouped import adapter_tiles
from inkling_tile_epilogue import pad_active_rows, tile_sources


def measure(args):
    torch.manual_seed(613)
    torch.use_deterministic_algorithms(True)
    counts = torch.tensor(
        json.loads(args.routes.read_text())["trials"][0]["counts"], device="cuda"
    )
    groups = torch.arange(len(counts), device="cuda").repeat_interleave(counts)
    owners, slots, tile = adapter_tiles(
        groups, counts.cumsum(0, dtype=torch.int32), trim=True
    )
    source = tile_sources(owners, slots, tile)

    def rand(*shape):
        return torch.randn(*shape, dtype=torch.bfloat16, device="cuda")

    def projection(ni, no):
        x, dy = rand(len(groups), ni), rand(len(groups), no)
        a, b = rand(len(counts), 16, ni), rand(len(counts), no, 16)
        padded = pad_active_rows(x, source, tile)
        grad = pad_active_rows(dy, source, tile, 2.0)
        sa, sb = a.index_select(0, owners), b.index_select(0, owners)
        middle = torch.bmm(padded, sa.mT)
        dmid = torch.bmm(grad, sb)
        partial = torch.bmm(grad.mT, middle, out_dtype=torch.float32)
        dx = torch.bmm(dmid, sa)

        def sum_grad():
            out = partial.new_zeros((len(counts), *partial.shape[1:]))
            return out.index_add_(0, owners, partial).bfloat16()

        ops = {
            "forward_pad_input": lambda: pad_active_rows(x, source, tile),
            "select_a": lambda: a.index_select(0, owners),
            "select_b": lambda: b.index_select(0, owners),
            "forward_contract": lambda: torch.bmm(padded, sa.mT),
            "forward_expand": lambda: torch.bmm(middle, sb.mT),
            "backward_pad_dy": lambda: pad_active_rows(dy, source, tile, 2.0),
            "backward_db_partial": lambda: torch.bmm(
                grad.mT, middle, out_dtype=torch.float32
            ),
            "backward_db_sum_cast": sum_grad,
            "backward_contract": lambda: torch.bmm(grad, sb),
            "backward_da_partial": lambda: torch.bmm(
                dmid.mT, padded, out_dtype=torch.float32
            ),
            "backward_expand": lambda: torch.bmm(dmid, sa),
            "backward_gather_dx": lambda: dx.flatten(0, 1).index_select(0, slots),
        }
        samples = {k: [] for k in ops}
        for fn in ops.values():
            fn()
        torch.cuda.synchronize()
        for i in range(args.repeats):
            for k in list(ops) if i % 2 == 0 else reversed(ops):
                start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                start.record()
                ops[k]()
                end.record()
                end.synchronize()
                samples[k].append(start.elapsed_time(end))
        return {k: {"median_ms": median(v), "ms": v} for k, v in samples.items()}

    timings = {"up": projection(2304, 2304), "down": projection(1152, 2304)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(
            {
                "assignments": len(groups),
                "tiles": len(owners),
                "tile_rows": tile,
                "rank": 16,
                "operand_values": "seeded random BF16",
                "timings": timings,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--routes",
        type=Path,
        default=Path(__file__).parent
        / "results/inkling/kernel-audit/elementwise/expert-graph.json",
    )
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--repeats", type=int, default=7)
    args = p.parse_args()
    if args.repeats < 1:
        p.error("repeats must be positive")
    measure(args)

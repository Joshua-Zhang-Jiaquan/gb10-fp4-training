"""Evaluate cuBLAS pointer-array contractions on a recorded Inkling expert histogram."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch

from inkling_grouped import adapter_tiles
from inkling_pointer import contract_rows
from inkling_tile_epilogue import pad_active_rows, tile_sources


def measure(args):
    torch.manual_seed(117)
    torch.use_deterministic_algorithms(True)
    counts = torch.tensor(
        json.loads(args.routes.read_text())["trials"][0]["counts"], device="cuda"
    )
    groups = torch.arange(counts.numel(), device="cuda").repeat_interleave(counts)
    owners, slots, tile = adapter_tiles(
        groups, counts.cumsum(0, dtype=torch.int32), trim=True
    )
    source = tile_sources(owners, slots, tile).view(-1, tile)
    rows = groups.numel()

    def trial(width, transposed):
        narrow = 16
        geometry = (narrow, width) if transposed else (width, narrow)
        weight = torch.randn(
            counts.numel(), *geometry, device="cuda", dtype=torch.bfloat16
        )
        x = torch.randn(rows, width, device="cuda", dtype=torch.bfloat16)

        def eager():
            selected = weight.index_select(0, owners)
            return torch.bmm(
                pad_active_rows(x, source.reshape(-1), tile),
                selected.mT if transposed else selected,
            )

        def pointer():
            return contract_rows(
                x, weight if transposed else weight.mT, owners, source, tile
            )

        reference, actual = eager(), pointer()
        difference = actual.float() - reference.float()
        times = {"eager": [], "pointer": []}
        for i in range(9):
            for name in times if i % 2 == 0 else reversed(times):
                start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                start.record()
                (eager if name == "eager" else pointer)()
                end.record()
                end.synchronize()
                times[name].append(start.elapsed_time(end))
        return {
            "width": width,
            "weight_transposed": transposed,
            "different": int(torch.count_nonzero(difference)),
            "elements": reference.numel(),
            "max_abs": difference.abs().max().item(),
            "ms": times,
            "median_ms": {name: median(samples) for name, samples in times.items()},
        }

    results = [
        trial(width, transposed)
        for width in (1152, 2304)
        for transposed in (False, True)
    ]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(
            {
                "operand_values": "seeded BF16",
                "active_rows": rows,
                "tiles": owners.numel(),
                "cases": results,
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
    p.add_argument("--out", type=Path, required=True)
    measure(p.parse_args())

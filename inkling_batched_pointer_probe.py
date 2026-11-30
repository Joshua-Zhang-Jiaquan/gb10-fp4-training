"""Evaluate cuBLAS pointer-array contractions on a recorded Inkling expert histogram."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch

from inkling_combine import OrderedCombine
from inkling_grouped import adapter_tiles, inverse_permutation
from inkling_pointer import contract_rows
from inkling_tile_epilogue import pad_active_rows, tile_sources
from inkling_weights import token_operands


def measure_methods(methods):
    for fn in methods.values():
        fn()
    times = {key: [] for key in methods}
    for i in range(9):
        for name in times if i % 2 == 0 else reversed(times):
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            methods[name]()
            end.record()
            end.synchronize()
            times[name].append(start.elapsed_time(end))
    return times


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

        def pointer(fused=False):
            return contract_rows(
                x,
                weight if transposed else weight.mT,
                owners,
                source,
                tile,
                fused_pointers=fused,
            )

        reference, actual = eager(), pointer()
        difference = actual.float() - reference.float()
        torch.testing.assert_close(pointer(True), actual, atol=0, rtol=0)
        methods = {
            "eager": eager,
            "pointer": pointer,
            "fused_pointers": lambda: pointer(True),
        }
        times = measure_methods(methods)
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
    if rows % 8:
        raise ValueError("expected eight expert assignments per token")
    tokens, width = rows // 8, 2304
    x = torch.randn(1, tokens, width, device="cuda", dtype=torch.bfloat16)
    # Shuffle this measured histogram into token order, then use the model's stable sort.
    token_groups = groups[torch.randperm(rows, device=x.device)]
    order = token_groups.argsort(stable=True)
    restore = inverse_permutation(order)
    sorted_x = x[:, order // 8].contiguous()
    pack = {
        "per_assignment": lambda: token_operands(sorted_x),
        "per_token_scatter": lambda: token_operands(x, restore=restore),
    }
    (q1, g1), (q2, g2) = (fn() for fn in pack.values())
    for first, second in zip((*q1, g1), (*q2, g2), strict=True):
        torch.testing.assert_close(first, second, atol=0, rtol=0)
    values = sorted_x.squeeze(0).detach().requires_grad_()
    weights = torch.randn(tokens, 8, device="cuda", requires_grad=True)
    dy = torch.randn_like(x.squeeze(0))

    def backward(direct):
        output = OrderedCombine.apply(values, restore, weights, dy.dtype, direct)
        return torch.autograd.grad(output, (values, weights), dy)

    route = {"ordered": lambda: backward(False), "ordered_dx": lambda: backward(True)}
    for first, second in zip(*(fn() for fn in route.values()), strict=True):
        torch.testing.assert_close(first, second, atol=0, rtol=0)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(
            {
                "operand_values": "seeded BF16",
                "active_rows": rows,
                "tiles": owners.numel(),
                "cases": results,
                "routing_data": "recorded expert counts, seeded assignment order and operands",
                "pack_ms_excluding_gather": measure_methods(pack),
                "combine_forward_and_backward_ms": measure_methods(route),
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

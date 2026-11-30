"""Compare ordered expert weight gradients on a measured 16,384-assignment histogram."""

import argparse
import json
from functools import partial
from pathlib import Path
from statistics import median
from unittest.mock import patch

import torch

import inkling_pointer as pointer
import inkling_tile_epilogue as epilogue
from inkling_batched_pointer_probe import measure_methods
from inkling_device_adapter import weight_gradient as streamed
from inkling_pointer import ordered_gradient, pointer_layout, weight_gradient


def partial_order(wide, narrow, source, transposed, reference):
    # Probe the actual FP32 partials before the cross-tile sum or BF16 rounding.
    with patch.object(epilogue, "tile_gradient", side_effect=lambda value, _: value):
        partials = reference()
    sample = 8192
    gen = torch.Generator(device=wide.device).manual_seed(187)

    def draw(n):
        return torch.randint(n, (sample,), device=wide.device, generator=gen)

    tile, col, rank = draw(len(narrow)), draw(wide.size(1)), draw(16)
    index = source.view(-1, 128)[tile].long()
    terms = (
        wide[index.clamp_min(0), col[:, None]].float() * narrow[tile, :, rank].float()
    )
    terms.masked_fill_(index < 0, 0)
    actual = partials[tile, rank, col] if transposed else partials[tile, col, rank]

    def ordered(columns):
        value = torch.zeros_like(actual)
        for column in columns:
            value = value + column
        return value

    sequential = ordered(terms.T)
    halves = ordered(terms[:, :64].T) + ordered(terms[:, 64:].T)
    interleaved = ordered(terms[:, ::2].T) + ordered(terms[:, 1::2].T)
    return {
        "sample": sample,
        "sequential_different": int((sequential != actual).sum()),
        "two_halves_different": int((halves != actual).sum()),
        "even_odd_different": int((interleaved != actual).sum()),
    }


def pointer_phases(reference):
    samples = {}

    def measured(module, name):
        original = getattr(module, name)

        def call(*args, **kwargs):
            a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            a.record()
            result = original(*args, **kwargs)
            b.record()
            samples.setdefault(name, []).append((a, b))
            return result

        return patch.object(module, name, side_effect=call)

    with (
        measured(pointer, "launch"),
        measured(pointer, "make_pointers"),
        measured(epilogue, "tile_gradient"),
    ):
        for _ in range(9):
            reference()
    torch.cuda.synchronize()
    return {k: [a.elapsed_time(b) for a, b in values] for k, values in samples.items()}


def run(routes, output):
    torch.manual_seed(931)
    torch.use_deterministic_algorithms(True)
    counts = torch.tensor(
        json.loads(routes.read_text())["trials"][0]["counts"], device="cuda"
    )
    ends = counts.cumsum(0, dtype=torch.int32)
    rows = int(ends[-1])
    owners, _, tile, source, bounds = pointer_layout(ends, rows)
    cases = []
    for width in (1152, 2304):
        for transposed in (False, True):
            wide = torch.randn(rows, width, device="cuda", dtype=torch.bfloat16)
            narrow = torch.randn(
                owners.numel(), tile, 16, device="cuda", dtype=torch.bfloat16
            )
            narrow.masked_fill_(source.view(-1, tile, 1) < 0, 0)
            methods = {
                "pointer": partial(
                    weight_gradient,
                    wide,
                    narrow,
                    owners,
                    source,
                    bounds,
                    transposed,
                    fused_pointers=True,
                )
            }
            for block in (32, 64, 128):
                for step in (16, 32, 64):
                    for swap in (False, True):
                        methods[f"stream-{block}-{step}-{int(swap)}"] = partial(
                            streamed,
                            wide,
                            narrow,
                            ends,
                            transposed,
                            bounds=bounds,
                            block=block,
                            step=step,
                            swap=swap,
                        )
            for config in range(6):
                methods[f"ordered-{config}"] = partial(
                    ordered_gradient,
                    wide,
                    narrow,
                    ends,
                    bounds,
                    transposed,
                    tuning=config,
                )
            reference = methods["pointer"]()
            results = {}
            for name, method in methods.items():
                actual = method()
                diff = actual.float() - reference.float()
                results[name] = {
                    "different": int((diff != 0).sum()),
                    "relative_l2": float(diff.norm() / reference.float().norm()),
                }
            for name, values in measure_methods(methods).items():
                results[name].update(samples_ms=values, median_ms=median(values))
            cases.append(
                {
                    "width": width,
                    "transposed": transposed,
                    "elements": reference.numel(),
                    "partial_order": partial_order(
                        wide, narrow, source, transposed, methods["pointer"]
                    ),
                    "pointer_phase_ms": pointer_phases(methods["pointer"]),
                    "results": results,
                }
            )
            print(
                width,
                transposed,
                min(results, key=lambda n: results[n]["median_ms"]),
                flush=True,
            )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(
            {
                "seed": 931,
                "rows": rows,
                "tiles": owners.numel(),
                "counts": counts.tolist(),
                "cases": cases,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--routes",
        type=Path,
        default=Path(__file__).parent
        / "results/inkling/kernel-audit/elementwise/expert-graph.json",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.routes, args.out)

"""Probe grouped activation scale layouts and per-head clipping on Inkling training shapes."""

import argparse
import json
from functools import partial
from pathlib import Path
from statistics import median

import torch

from inkling_batched_pointer_probe import measure_methods
from inkling_grouped import grouped_kernel_name, grouped_pack, scale_kernels
from inkling_weights import token_operands


def arrange(scales, out, ends, n, k):
    with torch.cuda.device(scales.device):
        stream = torch.cuda.current_stream()
        rc = scale_kernels(grouped_kernel_name()).grouped_arrange_scales(
            ends.data_ptr(),
            scales.data_ptr(),
            out.data_ptr(),
            ends.numel(),
            n,
            k,
            stream.cuda_stream,
        )
        if rc:
            raise RuntimeError(f"scale rearrangement returned CUDA status {rc}")
        for t in (scales, ends, out):
            t.record_stream(stream)
    return out


def compare(x, ends, n):
    k = x.shape[1]
    (q, scales, _), gains = token_operands(x.unsqueeze(0))
    direct_q, direct_scales, direct_gains = grouped_pack(x, ends, n)
    # Independent fills identify every byte written by the vendor layout.
    left = arrange(scales, torch.zeros_like(direct_scales), ends, n, k)
    right = arrange(scales, torch.full_like(direct_scales, 255), ends, n, k)
    valid = left == right
    checks = {
        "valid_scale_bytes": int(valid.sum()),
        "scale_differences": int((direct_scales[valid] != left[valid]).sum()),
        "payload_identical": torch.equal(q, direct_q),
        "gains_identical": torch.equal(gains, direct_gains),
    }
    if (
        checks["valid_scale_bytes"] != scales.numel()
        or checks["scale_differences"]
        or not checks["payload_identical"]
        or not checks["gains_identical"]
    ):
        raise AssertionError(checks)
    return checks


def measure_case(x, ends, n):
    k = x.shape[1]
    checks = compare(x, ends, n)
    (_, scales, _), _ = token_operands(x.unsqueeze(0))
    _, arranged, _ = grouped_pack(x, ends, n)

    def chained():
        (_, s, _), _ = token_operands(x.unsqueeze(0))
        return arrange(s, torch.empty_like(arranged), ends, n, k)

    methods = {
        "row_major_pack": lambda: token_operands(x.unsqueeze(0)),
        "arrange_only": lambda: arrange(scales, arranged, ends, n, k),
        "pack_then_arrange": chained,
        "direct_pack": lambda: grouped_pack(x, ends, n),
    }
    timings = measure_methods(methods)
    return {
        "n": n,
        "k": k,
        **checks,
        "samples_ms": timings,
        "median_ms": {name: median(v) for name, v in timings.items()},
    }


def run(routes, output):
    torch.manual_seed(1701)
    counts = json.loads(routes.read_text())["trials"][0]["counts"]
    ends = torch.tensor(counts, device="cuda").cumsum(0, dtype=torch.int32)
    cases = []
    for n, k in ((2304, 2304), (2304, 1152), (1152, 2304)):
        x = torch.randn(sum(counts), k, device="cuda", dtype=torch.bfloat16)
        cases.append(measure_case(x, ends, n))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps({"seed": 1701, "counts": counts, "cases": cases}, indent=2) + "\n"
    )


def measure_clip(heads, width, threshold, dtype):
    from inkling_head_clip import HeadClip, NativeHeadClip

    x = torch.randn(
        4, 512, heads, width, device="cuda", dtype=dtype, requires_grad=True
    )
    scale = torch.randn(heads, width, device="cuda")
    grad = torch.randn_like(x)

    def apply(mode):
        if mode == "native":
            y = NativeHeadClip.apply(x, scale, threshold)
        else:
            z = x.float() * scale
            if mode == "pointwise":
                y = HeadClip.apply(z, threshold, dtype)
            else:
                norm = torch.linalg.vector_norm(z, dim=-1, keepdim=True)
                y = (z * (threshold / (norm + 1e-6)).clamp(max=1)).to(dtype)
        return y.detach(), torch.autograd.grad(y, x, grad)[0]

    methods = {k: partial(apply, k) for k in ("eager", "pointwise", "native")}
    reference = methods["eager"]()
    exact = {}
    for name, fn in methods.items():
        result = fn()
        exact[name] = all(
            torch.equal(a, b) for a, b in zip(result, reference, strict=True)
        )
    if not all(exact.values()):
        raise ValueError(
            f"head clipping diverged at {heads=}, {width=}, {dtype=}: {exact}"
        )
    del reference, result
    peak = {}
    for name, fn in methods.items():
        torch.cuda.synchronize()
        start = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        result = fn()
        torch.cuda.synchronize()
        peak[name] = torch.cuda.max_memory_allocated() - start
        del result
    timings = measure_methods(methods)
    return {
        "heads": heads,
        "width": width,
        "threshold": threshold,
        "dtype": str(dtype),
        "outputs_and_input_gradients_equal": exact,
        "additional_peak_allocated_bytes": peak,
        "samples_ms": timings,
        "median_ms": {k: median(v) for k, v in timings.items()},
    }


def run_clips(output):
    torch.manual_seed(1702)
    torch.use_deterministic_algorithms(True)
    cases = [
        measure_clip(heads, width, threshold, dtype)
        for heads, width, threshold in (
            (24, 128, 22.6274169979695),
            (8, 128, 22.6274169979695),
            (24, 16, 8.0),
        )
        for dtype in (torch.bfloat16, torch.float32)
    ]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps({"seed": 1702, "batch": 4, "tokens": 512, "cases": cases}, indent=2)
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
    parser.add_argument("--head-clip", action="store_true")
    args = parser.parse_args()
    if args.head_clip:
        run_clips(args.out)
    else:
        run(args.routes, args.out)

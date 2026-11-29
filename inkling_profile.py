"""Capture native launches and device activity for a real Inkling workload."""

import argparse
import gzip
import json
import shutil
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.profiler import ProfilerActivity, profile, supported_activities

from inkling_eval import generation_trial
from inkling_model import add_adapters, load_packed
from inkling_weights import USE_FUSED_ROW_SCALE, USE_FUSED_UNPACK
from native import trace_launches


def category(name):
    n = name.lower()
    if any(
        s in n
        for s in (
            "pack_token_46",
            "pack16",
            "reorder",
            "inkling_unpack_pairs",
            "inkling_scale_rows",
            "arrange_inputs",
            "arrange_weights",
        )
    ):
        return "quantization_or_scale_layout"
    if any(
        s in n
        for s in ("grouped_nvfp4", "mxf4nvf4", "float_e2m1", "nv_float4", "blockscaled")
    ):
        return "native_fp4_gemm"
    if "memcpy" in n or "memset" in n:
        return "copies_and_initialization"
    if "gemm" in n or "cublas" in n:
        return "other_matrix_products"
    if "conv" in n:
        return "convolution"
    return "other_device_work"


def capture(action, model_dir, data, out, cuda_events=False):
    out.mkdir(parents=True, exist_ok=True)
    net, _ = load_packed(model_dir)
    ids = torch.tensor(
        np.load(data / "dev.npy")[0, :65], device="cuda", dtype=torch.long
    )[None]
    if action == "train":
        torch.manual_seed(180)
        add_adapters(net)
        net.train()
        optimizer = torch.optim.AdamW(
            [p for p in net.parameters() if p.requires_grad], lr=1e-4, fused=True
        )

        def workload():
            optimizer.zero_grad(set_to_none=True)
            logits = net(ids[:, :-1], use_cache=False).logits
            F.cross_entropy(logits.float()[0], ids[0, 1:]).backward()
            optimizer.step()
    else:

        def workload():
            generation_trial(net, ids[:, :-1], 2)

    workload()
    torch.cuda.synchronize()
    activities = [ProfilerActivity.CPU]
    if ProfilerActivity.CUDA in supported_activities():
        activities.append(ProfilerActivity.CUDA)
    profiler = (
        torch.autograd.profiler.profile(use_device="cuda", use_kineto=False)
        if cuda_events
        else profile(activities=activities, record_shapes=False, with_stack=False)
    )
    with (
        profiler as prof,
        trace_launches() as native,
    ):
        stream_begin, stream_end = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        start = time.perf_counter()
        stream_begin.record()
        workload()
        stream_end.record()
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
    by_kernel = defaultdict(float)
    by_operator = defaultdict(float)
    for event in prof.function_events if cuda_events else prof.events():
        if event.device_type == torch.autograd.DeviceType.CUDA:
            by_kernel[event.name] += event.self_device_time_total / 1000
        elif cuda_events and event.is_legacy:
            by_operator[event.name] += event.self_device_time_total / 1000
    by_category = defaultdict(float)
    for name, ms in by_kernel.items():
        by_category[category(name)] += ms
    total_device_ms = sum(by_category.values())
    native_ms = by_category.get("native_fp4_gemm", 0.0)
    raw = out / f"{action}.chrome.json"
    prof.export_chrome_trace(str(raw))
    with (
        raw.open("rb") as source,
        gzip.open(str(raw) + ".gz", "wb", compresslevel=1) as dest,
    ):
        shutil.copyfileobj(source, dest)
    raw.unlink()
    report = {
        "action": action,
        "fused_value_unpack": USE_FUSED_UNPACK,
        "fused_row_scale": USE_FUSED_ROW_SCALE,
        "compact_expert_activation": net.model.layers[0].mlp.experts.compact_activation,
        "grouped_products": net.model.layers[0].mlp.experts.grouped_products,
        "fused_combine": net.model.layers[0].mlp.experts.fused_combine,
        "segmented_adapter": net.model.layers[0].mlp.experts.segmented_adapter,
        "fused_swiglu": net.model.layers[0].mlp.experts.fused_swiglu,
        "input_positions": 64,
        "wall_seconds_with_profiler": seconds,
        "cuda_stream_span_ms": stream_begin.elapsed_time(stream_end),
        "native_wrapper_intervals_ms": sum(
            begin.elapsed_time(end) for begin, end, _ in native
        ),
        "wrapper_timing_basis": "CUDA stream intervals around native calls, including CUTLASS scale layout work and dispatch gaps",
        "timing_basis": (
            "sum of device kernel durations, may overlap across streams"
            if by_kernel
            else "no device kernel timestamps; native wrapper timings use CUDA stream events"
        ),
        "cuda_activity_available": bool(by_kernel),
        "operator_cuda_events_enabled": cuda_events,
        "operator_self_device_ms": dict(
            sorted(by_operator.items(), key=lambda item: -item[1])
        ),
        "operator_timing_basis": "PyTorch's legacy CUDA-event intervals with child operator intervals subtracted; includes stream dispatch gaps",
        "summed_device_ms": total_device_ms if by_kernel else None,
        "native_gemm_share_of_device_time": native_ms / total_device_ms
        if total_device_ms
        else None,
        "all_other_device_ms": total_device_ms - native_ms if by_kernel else None,
        "device_ms": dict(by_category),
        "device_ms_by_kernel": dict(sorted(by_kernel.items(), key=lambda t: -t[1])),
        "native_launches": [
            dict(**info, ms=a.elapsed_time(b)) for a, b, info in native
        ],
    }
    (out / f"{action}-profile.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                "action": action,
                "cuda_activity_available": bool(by_kernel),
                "device_ms": dict(by_category),
                "native_launch_count": len(native),
            }
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("train", "inference"))
    for key in ("model", "data", "out"):
        p.add_argument("--" + key, required=True, type=Path)
    p.add_argument(
        "--cuda-events",
        action="store_true",
        help="measure operator stream intervals independently of CUPTI kernel activity",
    )
    args = p.parse_args()
    capture(args.action, args.model, args.data, args.out, args.cuda_events)

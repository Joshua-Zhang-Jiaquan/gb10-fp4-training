"""Capture native launches and device activity for a real Inkling workload."""

import argparse
import gzip
import json
import os
import shutil
import time
from collections import defaultdict
from contextlib import ExitStack, contextmanager, nullcontext
from functools import wraps
from pathlib import Path
from unittest.mock import patch
from weakref import ref

import numpy as np
import torch
from torch.nn import functional as F
from torch.profiler import ProfilerActivity, profile, supported_activities

from inkling_eval import generation_trial
from inkling_model import add_adapters, load_packed
from inkling_weights import (
    USE_FUSED_ROW_SCALE,
    USE_FUSED_UNPACK,
    USE_NATIVE_TRANSPOSE,
    USE_REGISTER_PACK,
)
from native import summarize_trace, trace_launches


@contextmanager
def projection_intervals(enabled):
    """Time Python dispatch boundaries on the active CUDA stream for one update."""
    samples = defaultdict(list)
    with ExitStack() as stack:
        if enabled:
            import inkling_grouped as grouped
            import inkling_weights as weights
            from inkling_device_adapter import DeviceProjection
            from inkling_tile_epilogue import TiledProjection

            def instrument(module, symbol, label):
                original = getattr(module, symbol)

                @wraps(original)
                def measured(*args, **kwargs):
                    begin = torch.cuda.Event(enable_timing=True)
                    end = torch.cuda.Event(enable_timing=True)
                    begin.record()
                    result = original(*args, **kwargs)
                    end.record()
                    name = label(*args, **kwargs) if callable(label) else label
                    for category in (name,) if isinstance(name, str) else name:
                        samples[category].append((begin, end))
                    return result

                stack.enter_context(patch.object(module, symbol, measured))

            import inkling_head_clip as clip
            import inkling_message as message
            import inkling_pointer as pointer
            import inkling_relative as relative
            import inkling_sink as sink

            def sink_label(
                scores,
                bias,
                mask,
                sinks,
                dy,
                pre,
                stats,
                out,
                db,
                dk,
                scale,
                distance=None,
            ):
                operation = "relative_sink" if distance is not None else "compact_sink"
                return operation + ("_forward" if dy is None else "_backward")

            instrument(sink, "run_rows", sink_label)
            instrument(
                relative, "reverse_rows", "materialize_relative_forward_or_gradient"
            )

            def gate_rows_label(h, m, hi, mi, states, eps, f=None, g=None, dy=None):
                return "gate_paired_forward" if dy is None else "gate_combined_backward"

            def gate_mix_label(forget, gain, hidden, message, dy=None):
                return "gate_mix_forward" if dy is None else "gate_mix_backward"

            instrument(message, "paired_rows", gate_rows_label)
            instrument(message, "strided_mix", gate_mix_label)
            instrument(message, "gate_inverse", "gate_inverse_forward")
            instrument(clip, "native_clip", "head_clip_forward_and_backward")
            instrument(
                message, "native_join_backward", "message_gate_normalization_backward"
            )

            for fn in (
                "make_pointers",
                "pointer_layout",
                "contract_rows",
                "weight_gradient",
                "ordered_gradient",
            ):
                instrument(pointer, fn, fn)
            instrument(grouped, "grouped_pack", "direct_grouped_pack")
            for module, family in ((grouped, "grouped"), (weights, "dense")):
                instrument(
                    module, "token_operands", ("activation_pack", family + "_pack")
                )
                instrument(
                    module, "scale_product", ("row_scaling", family + "_row_scaling")
                )
            instrument(weights, "gemm", "dense_base_product")

            def grouped_label(x, ends, master, transpose, packed=None):
                direction = "grouped_input_gradient" if transpose else "grouped_forward"
                return "grouped_base_including_pack_and_scale", direction

            instrument(grouped, "product", grouped_label)
            instrument(
                grouped, "tiled_adapter", "adapter_forward_including_rematerialization"
            )
            instrument(grouped, "tiled_weight_grad", "adapter_weight_gradient")
            instrument(TiledProjection, "apply", "tiled_projection_including_base_add")
            instrument(
                DeviceProjection, "apply", "device_projection_including_base_add"
            )
        yield samples


@contextmanager
def backward_owners(model):
    """Map initial graph sequence numbers to the innermost measured forward module."""
    owners = {}
    families = {
        "InklingExperts",
        "Inkling2LoopTopKRouter",
        "Inkling2LoopMessageGate",
        "Inkling2LoopMessageAttentionResidual",
        "Inkling2LoopBlockAttentionResidual",
        "Inkling2LoopSlidingAttention",
        "Inkling2LoopFullAttention",
        "Inkling2LoopShortConvolution",
        "Inkling2LoopDynamicShortConvolution",
    }

    def install(stack, module, family):
        starts = []

        def begin(*_):
            starts.append(torch.autograd._get_sequence_nr())

        def end(*_):
            for sequence in range(starts.pop(), torch.autograd._get_sequence_nr()):
                owners.setdefault(sequence, family)

        stack.callback(module.register_forward_pre_hook(begin).remove)
        stack.callback(module.register_forward_hook(end, always_call=True).remove)

    with ExitStack() as stack:
        for name, module in model.named_modules():
            family = type(module).__name__.removeprefix("Parametrized")
            if family in families or name in ("lm_head", "logit_softcap"):
                install(stack, module, family if family in families else name)
        yield owners


def backward_nodes(loss, owners):
    """Measure initial forward-graph autograd nodes, including any recomputation they trigger."""
    times = defaultdict(list)
    starts = {}
    pairs = []
    handles = []
    seen = set()
    stack = [loss.grad_fn]
    while stack:
        node = stack.pop()
        if node in seen:
            continue
        seen.add(node)
        stack.extend(parent for parent, _ in node.next_functions if parent is not None)

        def begin(_, node=node):
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            starts[node] = event

        def end(*_, node=node):
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            pairs.append(
                (
                    owners.get(node._sequence_nr(), "outside measured modules"),
                    node.name(),
                    starts.pop(node),
                    event,
                )
            )

        handles.extend((node.register_prehook(begin), node.register_hook(end)))
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    try:
        loss.backward()
        torch.cuda.synchronize()
        seconds = time.perf_counter() - t0
    finally:
        for handle in handles:
            handle.remove()
    modules = defaultdict(lambda: defaultdict(list))
    for family, name, first, last in pairs:
        elapsed = first.elapsed_time(last)
        times[name].append(elapsed)
        modules[family][name].append(elapsed)
    rows = [
        {"name": name, "calls": len(v), "sum_ms": sum(v), "max_ms": max(v)}
        for name, v in times.items()
    ]
    return {
        "instrumented_backward_seconds": seconds,
        "loss": loss.item(),
        "nodes": sorted(rows, key=lambda row: -row["sum_ms"]),
        "by_forward_module": {
            family: {
                name: {"calls": len(items), "sum_ms": sum(items)}
                for name, items in costs.items()
            }
            for family, costs in modules.items()
        },
    }


class SavedTensorInventory:
    """Count references saved for backward and deduplicate the storages still live at a snapshot."""

    def __init__(self, model):
        self.modules = ["loss or optimizer"]
        self.registered = {
            t.untyped_storage().data_ptr()
            for t in (*model.parameters(), *model.buffers())
            if t.is_cuda and t.numel()
        }
        self.rows = {}
        self.references = []

    def pack(self, tensor):
        value = tensor.detach()
        if not value.is_cuda or not value.numel():
            return value, None
        key = (self.modules[-1], tuple(value.shape), str(value.dtype))
        if key not in self.rows:
            self.rows[key] = {
                "owner": key[0],
                "shape": key[1],
                "dtype": key[2],
                "saves": 0,
                "unpacks": 0,
                "bytes_per_reference": value.numel() * value.element_size(),
            }
        self.rows[key]["saves"] += 1
        self.references.append((ref(value), self.modules[-1]))
        return value, key

    def unpack(self, record):
        value, key = record
        if key is not None:
            self.rows[key]["unpacks"] += 1
        return value

    def snapshot(self):
        storages = {}
        owners = defaultdict(set)
        logical_by_owner = defaultdict(int)
        logical_bytes = count = 0
        for pointer, owner in self.references:
            t = pointer()
            if t is None:
                continue
            storage = t.untyped_storage()
            ptr = storage.data_ptr()
            storages[ptr] = storage.nbytes()
            owners[ptr].add(owner)
            logical_by_owner[owner] += t.numel() * t.element_size()
            logical_bytes += t.numel() * t.element_size()
            count += 1
        return {
            "owners": {
                name: {
                    "logical_bytes": logical,
                    "unique_storage_bytes": sum(
                        storages[ptr] for ptr, tags in owners.items() if name in tags
                    ),
                    "exclusive_storage_bytes": sum(
                        storages[ptr] for ptr, tags in owners.items() if tags == {name}
                    ),
                }
                for name, logical in sorted(logical_by_owner.items())
            },
            "live_references": count,
            "logical_bytes": logical_bytes,
            "unique_storages": len(storages),
            "unique_storage_bytes": sum(storages.values()),
            "registered_storage_bytes": sum(
                n for ptr, n in storages.items() if ptr in self.registered
            ),
        }


def capture_update(
    model_dir,
    data,
    out,
    checkpoint_every,
    nodes=False,
    checkpoint_regions=False,
    loss_chunk_rows=0,
    projection_phases=False,
    saved_tensors=False,
):
    """Profile a warmed 4×512 update with module intervals inside each phase."""
    from inkling_train import checkpoint_training_regions, chunked_head_loss, one_update

    out.mkdir(parents=True, exist_ok=True)
    if budget := os.getenv("INKLING_CUDA_BUDGET_GIB"):
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(float(budget) * 2**30 / total)
    torch.use_deterministic_algorithms(True)
    net, _ = load_packed(model_dir)
    short_conv_dx = os.getenv("INKLING_SHORT_CONV_DX") == "1"
    if short_conv_dx:
        from inkling_short_conv import enable_short_conv_dx

        enable_short_conv_dx(net)
    torch.manual_seed(20261129)
    add_adapters(net)
    if checkpoint_regions:
        checkpoint_training_regions(net, checkpoint_regions)
    elif checkpoint_every:
        net.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        for i, layer in enumerate(net.model.layers):
            layer.gradient_checkpointing = i % checkpoint_every == 0
    net.train()
    opt = torch.optim.AdamW(
        [p for p in net.parameters() if p.requires_grad], lr=1e-4, fused=True
    )
    rows = np.load(data / "train.npy", mmap_mode="r")
    if rows.shape[1] != 513 or len(rows) < 8:
        raise ValueError("expected at least eight 513-token training rows")
    one_update(net, opt, rows, 0, 4, loss_chunk_rows)
    torch.cuda.synchronize()
    inputs = torch.tensor(rows[4:8], device="cuda", dtype=torch.long)
    ids, targets = inputs[:, :-1].contiguous(), inputs[:, 1:].reshape(-1)

    def forward():
        if loss_chunk_rows:
            return net.model(input_ids=ids, use_cache=False).last_hidden_state.flatten(
                0, 1
            )
        return net(ids, use_cache=False).logits

    def objective(output):
        if loss_chunk_rows:
            return chunked_head_loss(net, output, targets, loss_chunk_rows)
        return F.cross_entropy(output.flatten(0, 1).float(), targets)

    if nodes:
        opt.zero_grad(set_to_none=True)
        capture = nullcontext()
        if short_conv_dx:
            from inkling_short_conv import measure_saved_weight_access

            capture = measure_saved_weight_access()
        with capture as samples:
            with backward_owners(net) as owners:
                loss = objective(forward())
            report = backward_nodes(loss, owners)
        if samples is not None:
            report["short_conv"] = {
                "calls": len(samples),
                "saved_tensor_access_ms": sum(
                    first.elapsed_time(ready) for first, ready, _ in samples
                ),
                "dx_allocation_and_launch_ms": sum(
                    ready.elapsed_time(last) for _, ready, last in samples
                ),
            }
        (out / "nodes.json").write_text(json.dumps(report, indent=2) + "\n")
        return
    events = []
    tracked = {
        "InklingExperts",
        "Inkling2LoopBlockAttentionResidual",
        "Inkling2LoopMessageAttentionResidual",
        "Inkling2LoopSlidingAttention",
        "Inkling2LoopFullAttention",
        "Inkling2LoopDynamicShortConvolution",
        "Inkling2LoopShortConvolution",
        "Inkling2LoopSoftcappedSwiGLU",
        "Inkling2LoopTopKRouter",
        "Inkling2LoopMessageGate",
        "Inkling2LoopRMSNorm",
    }

    def mark():
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        return event

    inventory = SavedTensorInventory(net) if saved_tensors else None

    def instrument(module, name):
        starts = []

        def start(*_):
            starts.append(mark())
            if inventory is not None:
                inventory.modules.append(name)

        def stop(*_):
            events.append((name, starts.pop(), mark()))
            if inventory is not None:
                inventory.modules.pop()

        module.register_forward_pre_hook(start)
        module.register_forward_hook(stop, always_call=True)

    for name, module in net.named_modules():
        cls = type(module).__name__.removeprefix("Parametrized")
        if name in ("model", "lm_head", "logit_softcap"):
            instrument(module, name)
        elif cls in tracked:
            instrument(module, cls)
    opt.zero_grad(set_to_none=True)
    hooks = (
        torch.autograd.graph.saved_tensors_hooks(inventory.pack, inventory.unpack)
        if inventory is not None
        else nullcontext()
    )
    with projection_intervals(projection_phases) as intervals, hooks:
        start = mark()
        output = forward()
        after_forward = mark()
        loss = objective(output)
        split = len(events)
        after_loss = mark()
        if inventory is not None:
            before_backward = inventory.snapshot()
        loss.backward()
        after_backward = mark()
        opt.step()
        end = mark()
        end.synchronize()

    def totals(items):
        sums = defaultdict(float)
        for name, first, last in items:
            sums[name] += first.elapsed_time(last) / 1000
        return dict(sorted(sums.items(), key=lambda pair: -pair[1]))

    expert = net.model.layers[0].mlp.experts
    result = {
        "checkpoint_every": checkpoint_every,
        "loss_chunk_rows": loss_chunk_rows,
        "checkpoint_regions": checkpoint_regions,
        "fast_relative_bias": net.fast_relative_bias,
        "fill_uninitialized_memory": torch.utils.deterministic.fill_uninitialized_memory,
        "short_conv_dx": short_conv_dx,
        "short_conv": os.getenv("INKLING_SHORT_CONV", "dx") if short_conv_dx else None,
        "experimental_settings": {
            key: os.environ[key]
            for key in sorted(os.environ)
            if key.startswith("INKLING_")
            and key
            in {
                "INKLING_JOIN_EXPERT_DX",
                "INKLING_OUTPUT_GATE",
                "INKLING_ROUTER_GATHER",
                "INKLING_RANK_TILES",
                "INKLING_ROUTE_ORDER",
                "INKLING_DYNAMIC_TAPS",
                "INKLING_NORM_CAST",
                "INKLING_GATHER_PACK",
                "INKLING_HEAD_CUTLASS",
                "INKLING_DENSE_SCALES",
            }
        },
        "native_transpose": USE_NATIVE_TRANSPOSE,
        "register_pack": USE_REGISTER_PACK,
        "fused_rms": getattr(net, "fused_rms", False),
        "message_mix": getattr(net, "message_mix", False),
        "joined_residual": getattr(net, "joined_residual", False),
        "fused_sink": getattr(net, "fused_sink", False),
        "predicted_positions": 2048,
        "grouped_products": expert.grouped_products,
        "segmented_adapter": expert.segmented_adapter,
        "tiled_adapter": expert.tiled_adapter,
        "pack_routed_input": expert.pack_routed_input,
        "fixed_tiles": os.getenv("INKLING_FIXED_TILES", "0") == "1",
        "head_clip": os.getenv("INKLING_HEAD_CLIP", "0"),
        "direct_scales": os.getenv("INKLING_DIRECT_SCALES", "0") == "1",
        "gather_input": expert.gather_input,
        "head_loss": os.environ.get("INKLING_HEAD_LOSS", "0"),
        "grouped_kernel": os.environ.get("INKLING_GROUPED_KERNEL", "cooperative"),
        "fused_swiglu": expert.fused_swiglu,
        "fused_combine": expert.fused_combine,
        "forward_s": start.elapsed_time(after_forward) / 1000,
        "ce_s": after_forward.elapsed_time(after_loss) / 1000,
        "backward_s": after_loss.elapsed_time(after_backward) / 1000,
        "opt_s": after_backward.elapsed_time(end) / 1000,
        "forward_modules_inclusive_s": totals(events[:split]),
        "checkpoint_recomputation_modules_inclusive_s": totals(events[split:]),
        "loss": loss.item(),
    }
    if inventory is not None:
        report = {
            "before_backward": before_backward,
            "loss": loss.item(),
            "rows": sorted(
                inventory.rows.values(),
                key=lambda v: v["saves"] * v["bytes_per_reference"],
                reverse=True,
            ),
        }
        (out / "saved-tensors.json").write_text(json.dumps(report, indent=2) + "\n")
    if projection_phases:
        result["inclusive_projection_stream_intervals"] = {
            name: {
                "calls": len(pairs),
                "seconds": sum(s.elapsed_time(e) for s, e in pairs) / 1000,
            }
            for name, pairs in intervals.items()
        }
    (out / "update-components.json").write_text(json.dumps(result, indent=2) + "\n")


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
    records = [dict(**info, ms=a.elapsed_time(b)) for a, b, info in native]
    report = {
        "action": action,
        "fused_value_unpack": USE_FUSED_UNPACK,
        "fused_row_scale": USE_FUSED_ROW_SCALE,
        "compact_expert_activation": net.model.layers[0].mlp.experts.compact_activation,
        "grouped_products": net.model.layers[0].mlp.experts.grouped_products,
        "fused_combine": net.model.layers[0].mlp.experts.fused_combine,
        "segmented_adapter": net.model.layers[0].mlp.experts.segmented_adapter,
        "tiled_adapter": net.model.layers[0].mlp.experts.tiled_adapter,
        "pack_routed_input": net.model.layers[0].mlp.experts.pack_routed_input,
        "fixed_tiles": os.getenv("INKLING_FIXED_TILES", "0") == "1",
        "head_clip": os.getenv("INKLING_HEAD_CLIP", "0"),
        "direct_scales": os.getenv("INKLING_DIRECT_SCALES", "0") == "1",
        "gather_input": net.model.layers[0].mlp.experts.gather_input,
        "head_loss": os.environ.get("INKLING_HEAD_LOSS", "0"),
        "grouped_kernel": os.environ.get("INKLING_GROUPED_KERNEL", "cooperative"),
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
        "native_launches": records,
        "submitted_matrix_work_by_wrapper": summarize_trace(records),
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
    p.add_argument("action", choices=("train", "inference", "update", "backward"))
    p.add_argument(
        "--checkpoint-regions",
        nargs="?",
        const="all",
        default=False,
        choices=(
            "all",
            "mixers",
            "residuals",
            "residuals-3",
            "residuals-4",
            "residuals-5",
            "dynamic-conv",
        ),
    )
    p.add_argument(
        "--projection-phases",
        action="store_true",
        help="time activation packing, GEMM wrappers and row scaling in a full update",
    )
    p.add_argument(
        "--loss-chunk-rows",
        type=int,
        default=0,
        help="profile the chunked vocabulary head and loss",
    )
    p.add_argument(
        "--checkpoint-every",
        type=int,
        default=1,
        help="for update profiles, zero disables layer checkpointing",
    )
    for key in ("model", "data", "out"):
        p.add_argument("--" + key, required=True, type=Path)
    p.add_argument(
        "--cuda-events",
        action="store_true",
        help="measure operator stream intervals independently of CUPTI kernel activity",
    )
    p.add_argument(
        "--saved-tensors",
        action="store_true",
        help="inventory autograd references and their live CUDA storage before backward",
    )
    p.add_argument(
        "--skip-empty-fill",
        action="store_true",
        help="profile deterministic training with allocation sentinel writes disabled",
    )
    args = p.parse_args()
    if args.skip_empty_fill:
        if args.action not in ("update", "backward"):
            p.error("--skip-empty-fill requires an update or backward training profile")
        torch.utils.deterministic.fill_uninitialized_memory = False
    if args.saved_tensors and args.action != "update":
        p.error("--saved-tensors requires update")
    if args.projection_phases and args.action != "update":
        p.error("--projection-phases requires update")
    if args.loss_chunk_rows < 0 or (
        args.loss_chunk_rows and args.action not in ("update", "backward")
    ):
        p.error(
            "--loss-chunk-rows requires a nonnegative value and an update or backward profile"
        )
    if args.checkpoint_regions and (
        args.action not in ("update", "backward") or args.checkpoint_every != 1
    ):
        p.error(
            "--checkpoint-regions requires an update or backward profile and checkpoint stride one"
        )
    if args.action in ("update", "backward"):
        if args.checkpoint_every < 0 or args.cuda_events:
            p.error(
                "update uses CUDA stream events and requires a nonnegative checkpoint stride"
            )
        capture_update(
            args.model,
            args.data,
            args.out,
            args.checkpoint_every,
            nodes=args.action == "backward",
            checkpoint_regions=args.checkpoint_regions,
            loss_chunk_rows=args.loss_chunk_rows,
            projection_phases=args.projection_phases,
            saved_tensors=args.saved_tensors,
        )
    else:
        capture(args.action, args.model, args.data, args.out, args.cuda_events)

"""Stage conversion, train one resumable LoRA round, or benchmark matched updates."""

import argparse
import gc
import hashlib
import json
import os
import resource
import time
from contextlib import nullcontext
from functools import wraps
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils.parametrize import cached
from torch.utils.checkpoint import checkpoint
from transformers import AutoTokenizer

from inkling_eval import (
    benchmark_inference,
    load_reference,
    paired_change,
    save_json,
    write_quality,
)
from inkling_model import (
    add_adapters,
    convert_experts,
    convert_linears,
    convert_rest,
    coverage,
    extract_text,
    load_packed,
    release_reader,
    save_packed,
)
from inkling_weights import (
    USE_FUSED_ROW_SCALE,
    USE_FUSED_UNPACK,
    USE_NATIVE_TRANSPOSE,
    USE_REGISTER_PACK,
    InklingProjection,
)
from native import current_trace, summarize_trace, trace_launches


def clock():
    torch.cuda.synchronize()
    return time.perf_counter()


def log(path, **row):
    with path.open("a") as f:
        print(json.dumps(row), file=f, flush=True)
    print(json.dumps(row), flush=True)


def prepare(args, tokenizer):
    timing = args.out / "prepare.jsonl"
    t = clock()
    full = load_reference(args.model)
    log(timing, stage="reference_load", seconds=clock() - t)
    official = write_quality(
        full,
        tokenizer,
        args.data,
        "dev",
        args.out / "official",
        backend="HF release conversion, BF16 expert compute",
    )
    benchmark_inference(
        full,
        args.data,
        args.out / "official",
        sample_sha=official["sample_sha256"],
        backend="transformers-decoded-release-bf16-eager",
    )
    text = extract_text(full)
    del full
    gc.collect()
    ids = torch.as_tensor(np.load(args.data / "dev.npy")[0, :-1], device="cuda").long()[
        None
    ]
    with torch.no_grad():
        sample = text(ids, use_cache=False).logits[0, [0, -1]].cpu().float().numpy()
    if hashlib.sha256(sample.tobytes()).hexdigest() != official["sample_sha256"]:
        raise RuntimeError("text extraction differs from official reference")
    previous = official
    dtypes = {}
    with release_reader(args.model) as reader:
        for stage in (
            "release_nvfp4",
            "mx_to_nvfp4",
            "attention",
            "head",
            "embedding",
            "router",
            "loop_controls",
            "all_text",
        ):
            t = clock()
            details = {}
            if stage == "release_nvfp4":
                details["equal_to_release_values"] = convert_experts(
                    text, 0, 20, reader
                )
            elif stage == "mx_to_nvfp4":
                convert_experts(text, 20, 24)
            elif stage in ("attention", "head"):
                convert_linears(text, reader, family=stage)
            else:
                dtypes.update(convert_rest(text, family=stage))
            if stage == "all_text":
                if any(p.numel() for p in text.parameters()):
                    raise RuntimeError(
                        "positive-size parameters remain outside packed masters"
                    )
                measured = coverage(text)
                # Includes all physical source vocabulary rows, excludes scale
                # metadata, vision and the auxiliary predictor.
                if measured["represented_values"] != 26_070_385_152:
                    raise RuntimeError(
                        f"packed inventory differs from release: {measured}"
                    )
            elapsed = clock() - t
            result = write_quality(text, tokenizer, args.data, "dev", args.out / stage)
            log(
                timing,
                stage=stage,
                conversion_s=elapsed,
                **details,
                **paired_change(previous, result),
            )
            previous = result
    t = clock()
    save_packed(text, dtypes, tokenizer, args.out / "packed-initial")
    log(
        timing,
        stage="initial_save",
        seconds=clock() - t,
        stored_bytes=sum(
            f.stat().st_size
            for f in (args.out / "packed-initial").iterdir()
            if f.is_file()
        ),
    )


def checkpoint_trace_contexts():
    records = current_trace()
    replay = trace_launches(records) if records is not None else nullcontext()
    return nullcontext(), replay


def checkpoint_training_regions(model, policy="all"):
    """Choose the training submodules whose activations will be recomputed."""
    from transformers.models.inkling2_loop import modeling_inkling2_loop as inkling

    regions = (
        inkling.Inkling2LoopBlockAttentionResidual,
        inkling.Inkling2LoopMessageAttentionResidual,
    )
    if policy in (True, "all", "mixers"):
        regions += (inkling.Inkling2LoopMessageGate,)
    if policy == "all" or policy is True:
        regions += (inkling.Inkling2LoopSparseMoeBlock,)
    elif policy == "dynamic-conv":
        regions = (inkling.Inkling2LoopDynamicShortConvolution,)
    elif policy not in (
        "mixers",
        "residuals",
        "residuals-3",
        "residuals-4",
        "residuals-5",
    ):
        raise ValueError("unknown regional checkpoint policy")
    min_states = (
        int(policy.rsplit("-", 1)[1])
        if isinstance(policy, str) and policy.startswith("residuals-")
        else 0
    )

    def wrap(module):
        original = module.forward

        @wraps(original)
        def forward(*args, **kwargs):
            if module.training and torch.is_grad_enabled():
                if min_states:
                    states = args[0] if args else kwargs["block_states"]
                    if states.size(-2) + 1 < min_states:
                        return original(*args, **kwargs)
                return checkpoint(
                    original,
                    *args,
                    use_reentrant=False,
                    context_fn=checkpoint_trace_contexts,
                    **kwargs,
                )
            return original(*args, **kwargs)

        return forward

    for module in model.modules():
        if isinstance(module, regions):
            module.forward = wrap(module)


def chunked_training_loss(model, ids, targets, chunk_rows):
    hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state.flatten(0, 1)
    return chunked_head_loss(model, hidden, targets, chunk_rows)


def chunked_head_loss(model, hidden, targets, chunk_rows):
    mode = os.getenv("INKLING_HEAD_LOSS", "0")
    if mode not in ("0", "fused", "retain", "compact"):
        raise ValueError("INKLING_HEAD_LOSS must be 0, fused, retain or compact")
    if mode != "0":
        from transformers.models.inkling2_loop.modeling_inkling2_loop import (
            Inkling2LoopSoftcap,
        )

        from inkling_head_loss import CompactSoftcappedLoss, SoftcappedLoss

    custom = (
        mode != "0"
        and hidden.is_cuda
        and isinstance(model.logit_softcap, Inkling2LoopSoftcap)
    )

    def block_loss(block, labels):
        logits = model.lm_head(block)
        if custom:
            loss = (
                CompactSoftcappedLoss
                if mode == "compact" and logits.dtype == torch.bfloat16
                else SoftcappedLoss
            )
            return loss.apply(logits, labels, model.logit_softcap.softcap)
        return F.cross_entropy(
            model.logit_softcap(logits.float()), labels, reduction="sum"
        )

    losses = []
    for block, labels in zip(
        hidden.split(chunk_rows), targets.split(chunk_rows), strict=True
    ):
        if custom and mode in ("retain", "compact"):
            loss = block_loss(block, labels)
        else:
            loss = checkpoint(
                block_loss,
                block,
                labels,
                use_reentrant=False,
                context_fn=checkpoint_trace_contexts,
            )
        losses.append(loss)
    return torch.stack(losses).sum() / targets.numel()


def one_update(model, optimizer, rows, first, microbatch, loss_chunk_rows=0):
    packed = getattr(model, "_packed_adapters", None)
    with packed.materialize(True) if packed is not None else nullcontext():
        return _update(model, optimizer, rows, first, microbatch, loss_chunk_rows)


def _update(model, optimizer, rows, first, microbatch, loss_chunk_rows):
    total = 2048 // (rows.shape[1] - 1)
    if total % microbatch or first + total > len(rows):
        raise ValueError("microbatch/data do not cover the requested update")
    losses = []
    optimizer.zero_grad(set_to_none=True)
    for offset in range(first, first + total, microbatch):
        values = rows[offset : offset + microbatch]
        if isinstance(values, torch.Tensor):
            values = values.to(device="cuda", dtype=torch.long)
        else:
            values = torch.tensor(values, dtype=torch.long, device="cuda")
        ids, targets = values[:, :-1].contiguous(), values[:, 1:].reshape(-1)
        if loss_chunk_rows:
            loss = chunked_training_loss(model, ids, targets, loss_chunk_rows)
        else:
            logits = model(ids, use_cache=False).logits
            loss = F.cross_entropy(logits.flatten(0, 1).float(), targets)
        (loss * (microbatch / total)).backward()
        losses.append(loss.detach())
    optimizer.step()
    return torch.stack(losses).mean()


class CapturedUpdate:
    """Replay a complete update with new token rows and the optimizer's live state."""

    def __init__(
        self,
        model,
        optimizer,
        microbatch,
        loss_chunk_rows,
        stream=None,
        retain_graph=False,
    ):
        self.retain_graph = retain_graph
        self.stream = stream
        self.model = model
        self.optimizer = optimizer
        self.microbatch = microbatch
        self.loss_chunk_rows = loss_chunk_rows
        self.graph = None
        self.capture_seconds = None

    def run(self, batch):
        if batch.ndim != 2 or batch.shape[0] * (batch.shape[1] - 1) != 2048:
            raise ValueError(
                "CUDA Graph update requires exactly 2,048 predicted positions"
            )
        if self.graph is not None and tuple(batch.shape) != tuple(self.values.shape):
            raise ValueError("CUDA Graph input shape changed after capture")
        # The data copy always runs before replay on the current CUDA stream.
        # Copy the read-only NumPy slice to an owned staging tensor.
        host = torch.tensor(batch, dtype=torch.long)
        if self.graph is None:
            self.values = torch.empty_like(host, device="cuda")
        self.values.copy_(host)
        if self.graph is None:
            self.optimizer.zero_grad(set_to_none=True)
            start = clock()
            self.graph = (
                torch.cuda.CUDAGraph(keep_graph=True)
                if self.retain_graph
                else torch.cuda.CUDAGraph()
            )
            from inkling_relative import uncached_training_positions

            with (
                uncached_training_positions(self.values.size(1) - 1),
                torch.cuda.graph(self.graph, stream=self.stream),
            ):
                self.loss = one_update(
                    self.model,
                    self.optimizer,
                    self.values,
                    0,
                    self.microbatch,
                    self.loss_chunk_rows,
                )
            self.capture_seconds = clock() - start
        self.graph.replay()
        return self.loss


def snapshot(path, model, optimizer, step, identity):
    trainable = {
        n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad
    }
    packed = getattr(model, "_packed_adapters", None)
    if packed is not None:
        trainable = {
            n: {k: v.cpu() for k, v in values.items()}
            for n, values in packed.tensors().items()
        }
    tmp = path.with_suffix(".tmp")
    torch.save(
        {
            "adapters": trainable,
            "optimizer": optimizer.state_dict(),
            "step": step,
            "rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(),
            "identity": identity,
        },
        tmp,
    )
    os.replace(tmp, path)


def restore(path, model, optimizer, identity):
    data = torch.load(path, map_location="cpu", weights_only=True)
    if identity != data["identity"]:
        raise ValueError("resume configuration or input hashes differ")
    trainable = {n: p for n, p in model.named_parameters() if p.requires_grad}
    packed = getattr(model, "_packed_adapters", None)
    if packed is not None:
        packed.load(data["adapters"])
    elif trainable.keys() != data["adapters"].keys():
        raise ValueError("adapter names changed")
    with torch.no_grad():
        for name, dest in trainable.items():
            dest.copy_(data["adapters"][name])
    optimizer.load_state_dict(data["optimizer"])
    torch.set_rng_state(data["rng"])
    torch.cuda.set_rng_state(data["cuda_rng"])
    return data["step"]


def update_signature(model, optimizer, loss):
    digest = hashlib.sha256()
    packed = getattr(model, "_packed_adapters", None)
    if packed is not None:
        for name, entry in packed.tensors().items():
            digest.update(name.encode())
            for value in (*entry.values(), *optimizer.moments.get(name, {}).values()):
                digest.update(
                    value.detach()
                    .reshape(-1)
                    .view(torch.uint8)
                    .cpu()
                    .contiguous()
                    .numpy()
                )
        digest.update(packed.iteration.cpu().numpy().tobytes())
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        digest.update(name.encode())
        for value in (param, *optimizer.state[param].values()):
            raw = (
                value.detach().reshape(-1).view(torch.uint8).cpu().contiguous().numpy()
            )
            digest.update(memoryview(raw))
    return {
        "loss": loss.item(),
        "parameter_and_optimizer_sha256": digest.hexdigest(),
        "cuda_rng_sha256": hashlib.sha256(
            torch.cuda.get_rng_state().numpy().tobytes()
        ).hexdigest(),
    }


def compact_for_training(args):
    override = os.environ.get("INKLING_COMPACT_EXPERT_ACTIVATION")
    if override is not None:
        if override not in ("0", "1"):
            raise ValueError("INKLING_COMPACT_EXPERT_ACTIVATION must be 0 or 1")
        return override == "1"
    if args.resume or args.action in ("verify", "remerge"):
        source = args.training_run if args.action == "remerge" else args.out
        with (source / "updates.jsonl").open() as history:
            for line in history:
                record = json.loads(line)
                if record["stage"] == "load":
                    return record.get("compact_expert_activation", False)
        raise ValueError(f"missing original training settings in {source}")
    return args.action == "train"


def train(args, tokenizer):
    if not getattr(args, "cuda_graph", False):
        return _train(args, tokenizer)
    # Populate immutable weight-layout caches on the same stream that will
    # capture their consumers. CUDA disallows captured waits on outside work.
    caller = torch.cuda.current_stream()
    training_stream = torch.cuda.Stream()
    training_stream.wait_stream(caller)
    try:
        with torch.cuda.stream(training_stream):
            return _train(args, tokenizer, training_stream)
    finally:
        caller.wait_stream(training_stream)


def _train(args, tokenizer, training_stream=None):
    if args.tf32_matmul:
        torch.set_float32_matmul_precision("high")
    if args.cuda_budget_gib is not None:
        total = torch.cuda.get_device_properties(0).total_memory
        fraction = args.cuda_budget_gib * 2**30 / total
        if not 0 < fraction <= 1:
            raise ValueError(
                "CUDA allocation budget exceeds the reported device capacity"
            )
        torch.cuda.set_per_process_memory_fraction(fraction, 0)
    torch.use_deterministic_algorithms(True)
    timing = args.out / "updates.jsonl"
    t = clock()
    model, dtypes = load_packed(args.model)
    short_conv_dx = os.environ.get("INKLING_SHORT_CONV_DX") == "1"
    if short_conv_dx:
        from inkling_short_conv import enable_short_conv_dx

        enable_short_conv_dx(model)
    compact = compact_for_training(args)
    for layer in model.model.layers:
        layer.mlp.experts.compact_activation = compact
    load_s = clock() - t
    torch.manual_seed(args.seed + args.round)
    add_adapters(model)
    if args.checkpoint_regions:
        checkpoint_training_regions(model, args.checkpoint_regions)
    elif args.checkpointing:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={
                "use_reentrant": False,
                "context_fn": checkpoint_trace_contexts,
            }
        )
        if args.checkpoint_every > 1:
            for index, layer in enumerate(model.model.layers):
                layer.gradient_checkpointing = index % args.checkpoint_every == 0
    model.train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    adapters = [
        mod
        for mod in model.modules()
        if isinstance(mod, InklingProjection) and mod.rank
    ]
    adapter_inventory = {
        "rank": 16,
        "alpha": 32,
        "adapted_projection_modules": len(adapters),
        "adapted_physical_matrices": sum(mod.a.size(0) for mod in adapters),
        "trainable_parameters": sum(p.numel() for p in trainable),
        "adapter_bytes": sum(p.numel() * p.element_size() for p in trainable),
    }
    use_graph = getattr(args, "cuda_graph", False)
    packed = None
    if getattr(args, "adapter_storage", "bf16") == "nvfp4":
        from inkling_packed_adapter import PackedAdamW, PackedAdapters

        packed = PackedAdapters(
            model, args.seed, args.round, args.adapter_scales, args.adapter_kernel
        )
        model._packed_adapters = packed
        opt = PackedAdamW(packed, args.lr, use_graph)
        adapter_inventory["adapter_bytes"] = sum(
            v.numel() * v.element_size()
            for entry in packed.tensors().values()
            for v in entry.values()
        )
    else:
        opt = torch.optim.AdamW(trainable, lr=args.lr, fused=True, capturable=use_graph)
    del trainable
    if args.compute == "cached-bf16":
        for mod in model.modules():
            if isinstance(mod, InklingProjection):
                mod.cache_bf16_control()
    rows = np.load(args.data / "train.npy", mmap_mode="r")
    manifest = json.loads((args.data / "manifest.json").read_text())
    per_update = 2048 // manifest["sequence_length"]
    identity = {
        "base_path": str(args.model.resolve()),
        "round": args.round,
        "seed": args.seed,
        "lr": args.lr,
        "microbatch": args.microbatch,
        "checkpointing": args.checkpointing,
        "compute": args.compute,
        "train_sha256": manifest["array_sha256"]["train"],
        "round_steps": args.steps,
        "merge_scales": args.merge_scales,
        "fused_value_unpack": USE_FUSED_UNPACK,
    }
    if model.model.layers[0].mlp.experts.compact_activation:
        identity["compact_expert_activation"] = True
    if os.getenv("INKLING_ROUTER_GATHER") == "1":
        identity["router_gather"] = True
    if os.getenv("INKLING_RANK_TILES") == "1":
        identity["rank_tiles"] = True
    if os.getenv("INKLING_ROUTE_ORDER") == "1":
        identity["route_order"] = True
    if os.getenv("INKLING_DYNAMIC_TAPS") == "1":
        identity["dynamic_taps"] = True
    if os.getenv("INKLING_NORM_CAST") == "1":
        identity["norm_cast"] = True
    if packed is not None:
        identity.update(
            adapter_storage="nvfp4",
            adapter_scales=packed.policy,
            adapter_kernel=args.adapter_kernel,
        )
    if os.getenv("INKLING_DENSE_SCALES") == "1":
        identity["dense_scales"] = True
    if os.getenv("INKLING_HEAD_CUTLASS") == "1":
        identity["head_cutlass"] = True
    if os.getenv("INKLING_GATHER_PACK") == "1":
        identity["gather_pack"] = True
    if os.getenv("INKLING_OUTPUT_GATE") == "1":
        identity["output_gate"] = True
    if mode := os.getenv("INKLING_JOIN_EXPERT_DX"):
        if mode not in ("0", "1", "stream", "both", "reuse"):
            raise ValueError("unknown expert gradient schedule")
        if mode != "0":
            identity["join_expert_dx"] = True if mode == "1" else mode
    if not torch.utils.deterministic.fill_uninitialized_memory:
        identity["skip_empty_fill"] = True
    if args.checkpointing and args.checkpoint_every > 1:
        identity["checkpoint_every"] = args.checkpoint_every
    if args.checkpoint_regions:
        identity["checkpoint_regions"] = (
            True if args.checkpoint_regions == "all" else args.checkpoint_regions
        )
    if args.loss_chunk_rows:
        identity["loss_chunk_rows"] = args.loss_chunk_rows
    if use_graph:
        identity["cuda_graph"] = True
    if getattr(model, "fused_head_clip", False):
        identity["fused_head_clip"] = model.fused_head_clip
    if args.cache_controls:
        identity["cache_controls"] = True
    if args.loss_chunk_rows and os.getenv("INKLING_HEAD_LOSS", "0") != "0":
        identity["head_loss"] = os.environ["INKLING_HEAD_LOSS"]
    if model.fast_relative_bias:
        identity["fast_relative_bias"] = model.fast_relative_bias
    if model.fused_rms:
        identity["fused_rms"] = model.fused_rms
    if model.message_mix:
        identity["message_mix"] = model.message_mix
    if model.joined_residual:
        identity["joined_residual"] = model.joined_residual
    if torch.get_float32_matmul_precision() != "highest":
        identity["float32_matmul_precision"] = torch.get_float32_matmul_precision()
    if model.fused_sink:
        identity["fused_sink"] = model.fused_sink
    if USE_REGISTER_PACK and args.compute == "native":
        identity["register_pack"] = True
    if USE_NATIVE_TRANSPOSE and args.compute == "native":
        identity["native_transpose"] = True
    if short_conv_dx:
        identity["short_conv_dx"] = True
        if os.getenv("INKLING_SHORT_CONV", "dx") != "dx":
            identity["short_conv"] = os.environ["INKLING_SHORT_CONV"]
    experts = model.model.layers[0].mlp.experts
    if experts.grouped_products and args.compute == "native":
        if experts.tiled_adapter:
            identity["tiled_adapter"] = experts.tiled_adapter
        from inkling_grouped import grouped_kernel_name

        if grouped_kernel_name() != "cooperative":
            identity["grouped_kernel"] = grouped_kernel_name()
        if os.getenv("INKLING_DIRECT_SCALES", "0") == "1":
            identity["direct_scales"] = True
        if (
            experts.tiled_adapter == "ordered-grad"
            and os.getenv("INKLING_FIXED_TILES", "0") == "1"
        ):
            identity["fixed_tiles"] = True
        if experts.gather_input:
            identity["gather_input"] = True
        if experts.pack_routed_input:
            identity["pack_routed_input"] = True
        if experts.fused_combine:
            identity["fused_combine"] = experts.fused_combine
        identity.update(
            grouped_products=True,
            fused_swiglu=experts.fused_swiglu,
            segmented_adapter=experts.segmented_adapter,
        )
    snapshot_path = args.out / "resume.pt"
    first = (args.round - 1) * args.steps * per_update

    def step_loss(step, optimizer):
        # Inkling's registered parametrizations are frozen packed controls.
        # The LoRA parameters are ordinary Parameters. Discard decoded
        # controls after each update, before any save, merge or evaluation.
        with cached() if args.cache_controls else nullcontext():
            return one_update(
                model,
                optimizer,
                rows,
                first + step * per_update,
                args.microbatch,
                args.loss_chunk_rows,
            )

    if args.action == "verify":
        step = restore(args.out / "parity-step1.pt", model, opt, identity)
        loss = step_loss(step, opt)
        measured = update_signature(model, opt, loss)
        expected = json.loads((args.out / "parity-step2.json").read_text())
        save_json(
            args.out / "resume-verification.json",
            {
                "matches": measured == expected,
                "observed": measured,
                "expected": expected,
            },
        )
        if expected != measured:
            raise RuntimeError(
                "fresh-process next update differs from uninterrupted training"
            )
        return
    source_run = args.training_run if args.action == "remerge" else args.out
    if args.action == "remerge":
        source_steps = (source_run / "updates.jsonl").read_text().splitlines()
        config = next(r for r in map(json.loads, source_steps) if r["stage"] == "load")
        # Changing the scale policy only affects the merge, after the last update.
        source_identity = dict(identity, merge_scales=config["merge_scales"])
        start = restore(source_run / "resume.pt", model, opt, source_identity)
        if start != args.steps:
            raise ValueError("remerge requires a completed training round")
    else:
        start = restore(snapshot_path, model, opt, identity) if args.resume else 0
    if not args.resume and (snapshot_path.exists() or timing.exists()):
        raise FileExistsError(f"choose a new output directory or resume {args.out}")
    log(
        timing,
        stage="load",
        fused_row_scale=USE_FUSED_ROW_SCALE,
        load_s=load_s,
        prefetch_next_shard=os.getenv("INKLING_PREFETCH_SHARD", "0") == "1",
        mmap_load=os.getenv("INKLING_MMAP_LOAD", "0") == "1",
        first_step=start,
        cuda_budget_gib=args.cuda_budget_gib,
        cuda_free_and_total_after_setup_bytes=torch.cuda.mem_get_info(),
        adapters=adapter_inventory,
        **identity,
    )
    if args.action == "train" and start == 0:
        model.eval()
        write_quality(model, tokenizer, args.data, "dev", args.out / "before")
        model.train()
    runner = (
        CapturedUpdate(
            model,
            opt,
            args.microbatch,
            args.loss_chunk_rows,
            training_stream,
            getattr(args, "graph_inventory", False),
        )
        if use_graph
        else None
    )
    torch.cuda.reset_peak_memory_stats()
    for step in range(start, args.stop_after or args.steps):
        t = clock()
        events = []
        captured = False
        if packed is not None:
            opt.profile_next = step == 1
            opt.capture_diagnostic = (
                args.action == "train" and args.round == 1 and step == 1
            )
        audit = getattr(args, "adapter_audit", False) and step + 1 in (1, 16, 64, 128)
        if audit and runner is not None and runner.graph is not None:
            # An eager backward needs its own workspace. Release the previous
            # graph pool first and recapture when ordinary updates resume.
            opt.zero_grad(set_to_none=True)
            del loss
            runner.loss = runner.values = None
            runner.graph.reset()
            runner.graph = None
            torch.cuda.empty_cache()
        replayed = runner is not None and step >= start + 2 and not audit
        if replayed:
            captured = runner.graph is None
            at = first + step * per_update
            with cached() if args.cache_controls else nullcontext():
                loss = runner.run(rows[at : at + per_update])
        else:
            from inkling_adapter_audit import observe

            with (
                trace_launches(events) if step == 1 else nullcontext(),
                observe(model, opt, step + 1, args.out / "adapter-audit")
                if audit
                else nullcontext(),
            ):
                loss = step_loss(step, opt)
        elapsed = clock() - t
        if packed is not None and opt.phase_events is not None:
            marks = opt.phase_events
            save_json(
                args.out / "adapter-optimizer-timing.json",
                {
                    "step": step + 1,
                    "eager": True,
                    "prepare_ms": marks[0].elapsed_time(marks[1]),
                    "fused_adamw_ms": marks[1].elapsed_time(marks[2]),
                    "nvfp4_repack_ms": marks[2].elapsed_time(marks[3]),
                },
            )
            opt.phase_events = None
        if not torch.isfinite(loss):
            raise FloatingPointError(f"nonfinite training loss at update {step + 1}")
        log(
            timing,
            stage="update",
            step=step + 1,
            loss=loss.item(),
            seconds=elapsed,
            **(
                {
                    "graph_replay": replayed,
                    "graph_capture_seconds": runner.capture_seconds
                    if captured
                    else None,
                }
                if runner is not None
                else {}
            ),
            predicted_tokens_s=2048 / elapsed,
            peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(),
            process_peak_host_rss_bytes=resource.getrusage(
                resource.RUSAGE_SELF
            ).ru_maxrss
            * 1024,
            traced=bool(events) or audit,
        )
        if events:
            records = [dict(**info, ms=a.elapsed_time(b)) for a, b, info in events]
            save_json(args.out / "training-trace.json", records)
            save_json(
                args.out / "training-native-summary.json", summarize_trace(records)
            )
        if args.action == "train" and args.round == 1 and step == 0:
            snapshot(args.out / "parity-step1.pt", model, opt, 1, identity)
        if args.action == "train" and args.round == 1 and step == 1:
            save_json(
                args.out / "parity-step2.json", update_signature(model, opt, loss)
            )
            grad = (
                opt.expert_grad
                if packed is not None
                else model.model.layers[6].mlp.experts.up.b.grad.abs().amax((1, 2))
            )
            save_json(
                args.out / "loop-expert-gradients.json",
                {
                    "physical_layer": 6,
                    "pass_count": 3,
                    "expert_max_abs_grad": grad.tolist(),
                },
            )
        if args.action == "train" and (
            (step + 1) % args.save_every == 0
            or step + 1 in (args.stop_after, args.steps)
        ):
            t = clock()
            snapshot(snapshot_path, model, opt, step + 1, identity)
            log(timing, stage="resume_save", step=step + 1, seconds=clock() - t)
    if getattr(args, "graph_inventory", False):
        from inkling_graph_inventory import inventory

        save_json(args.out / "graph-inventory.json", inventory(runner.graph))
    del runner
    if packed is not None:
        save_json(
            args.out / "adapter-persistence.json", packed.inventory_at_boundary(opt)
        )
    if args.action == "bench" and args.verify_bench_state:
        save_json(args.out / "bench-state.json", update_signature(model, opt, loss))
    if args.action == "bench" and args.bench_dev:
        opt.zero_grad(set_to_none=True)
        model.eval()
        write_quality(model, tokenizer, args.data, "dev", args.out / "live")
    if args.action == "bench" or (args.stop_after and args.stop_after < args.steps):
        return
    opt.zero_grad(set_to_none=True)
    del opt
    model.eval()
    before = json.loads((source_run / "before/dev.json").read_text())
    live = write_quality(model, tokenizer, args.data, "dev", args.out / "live")
    if args.action == "remerge":
        prior = json.loads((source_run / "live/dev.json").read_text())
        for key in ("sample_sha256", "documents", "prompts"):
            if live[key] != prior[key]:
                raise ValueError(f"the pre-merge {key} differs from the training run")
        log(
            timing,
            stage="remerge_input",
            source=str(source_run),
            original_merge_scales=config["merge_scales"],
        )
    generator = torch.Generator(device="cuda").manual_seed(
        args.seed + 5000 + args.round
    )
    t = clock()
    stats = {}
    for name, mod in model.named_modules():
        if isinstance(mod, InklingProjection) and mod.rank:
            count, active = mod.master.merge(
                mod.a, mod.b, mod.factor, generator, args.merge_scales
            )
            stats[name] = {"changed_codes": count.item(), "active_experts": active}
            if packed is None:
                mod.reset()
            else:
                mod.rank = 0
                del mod.packed_a, mod.packed_b
    if packed is not None:
        del model._packed_adapters
        packed.entries.clear()
    log(timing, stage="merge", seconds=clock() - t)
    save_json(args.out / "merge.json", stats)
    merged = write_quality(model, tokenizer, args.data, "dev", args.out / "merged")
    save_json(
        args.out / "quality-changes.json",
        {
            "adapter_effect": paired_change(before, live),
            "merge_cost": paired_change(live, merged),
            "retained_effect": paired_change(before, merged),
        },
    )
    t = clock()
    save_packed(model, dtypes, tokenizer, args.out / "packed")
    log(
        timing,
        stage="save",
        seconds=clock() - t,
        pipelined=os.getenv("INKLING_PIPELINED_SAVE", "0") == "1",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=("prepare", "train", "bench", "verify", "remerge")
    )
    for key in ("model", "data", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument(
        "--adapter-audit",
        action="store_true",
        help="sample actual rounding and layer outputs on updates 1, 16, 64 and 128",
    )
    parser.add_argument("--adapter-storage", choices=("bf16", "nvfp4"), default="bf16")
    parser.add_argument(
        "--adapter-scales", choices=("refit", "preserve"), default="refit"
    )
    parser.add_argument(
        "--adapter-kernel",
        choices=("decoded", "fused", "direct", "hybrid"),
        default="decoded",
    )
    parser.add_argument("--round", type=int, default=1)
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--stop-after", type=int)
    parser.add_argument("--save-every", type=int, default=32)
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument("--microbatch", type=int, choices=(1, 2, 4), default=1)
    parser.add_argument(
        "--cuda-budget-gib",
        type=float,
        default=os.getenv("INKLING_CUDA_BUDGET_GIB"),
        help="optional cap on PyTorch CUDA allocations for shared-memory hosts",
    )
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument(
        "--merge-scales", choices=("preserve", "refit"), default="refit"
    )
    parser.add_argument(
        "--compute", choices=("native", "cached-bf16"), default="native"
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--training-run",
        type=Path,
        help="completed round to replay under a different merge scale policy",
    )
    parser.add_argument(
        "--cuda-graph",
        action="store_true",
        help="capture the optimizer update after two eager updates and replay it on subsequent batches",
    )
    parser.add_argument(
        "--skip-empty-fill",
        action="store_true",
        help="skip PyTorch sentinel writes for uninitialized allocations while retaining deterministic algorithms",
    )
    parser.add_argument(
        "--graph-inventory",
        action="store_true",
        help="retain the captured benchmark graph and count CUDA nodes by type and kernel symbol",
    )
    parser.add_argument("--checkpointing", action="store_true")
    parser.add_argument(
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
        help="residuals checkpoints residual mixing, a numeric suffix sets its minimum stack depth, mixers includes gates, all includes the MoE, and dynamic-conv checkpoints only the dynamic K/V convolutions",
    )
    parser.add_argument(
        "--tf32-matmul",
        action="store_true",
        help="allow reduced internal precision for CUDA FP32 matrix products",
    )
    parser.add_argument(
        "--cache-controls",
        action="store_true",
        help="cache frozen, decoded parametrized controls for one update",
    )
    parser.add_argument(
        "--loss-chunk-rows",
        type=int,
        default=0,
        help="checkpoint the vocabulary head and loss in chunks of this many token rows",
    )
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=1,
        help="checkpoint every Nth physical layer, starting at layer zero",
    )
    parser.add_argument(
        "--bench-dev",
        action="store_true",
        help="score live adapters on development data after the timed updates",
    )
    parser.add_argument(
        "--verify-bench-state",
        action="store_true",
        help="hash final adapters, optimizer and RNG after timed benchmark updates",
    )
    args = parser.parse_args()
    if args.adapter_storage == "bf16" and (
        args.adapter_kernel != "decoded" or args.adapter_scales != "refit"
    ):
        parser.error("packed kernel and scale options require --adapter-storage nvfp4")
    if args.adapter_audit and args.graph_inventory:
        parser.error(
            "collect the update diagnostics and graph inventory in separate runs"
        )
    if args.skip_empty_fill:
        if args.action not in ("train", "bench", "verify", "remerge"):
            parser.error("--skip-empty-fill applies to training and replay")
        torch.utils.deterministic.fill_uninitialized_memory = False
    if args.graph_inventory and (
        args.action != "bench"
        or not args.cuda_graph
        or args.resume
        or (args.stop_after or args.steps) < 3
    ):
        parser.error(
            "--graph-inventory requires a fresh --cuda-graph bench of at least three updates"
        )
    if args.checkpoint_regions and (
        not args.checkpointing or args.checkpoint_every != 1
    ):
        parser.error(
            "--checkpoint-regions requires --checkpointing with checkpoint stride one"
        )
    if args.loss_chunk_rows < 0:
        parser.error("--loss-chunk-rows must be nonnegative")
    if args.checkpoint_every < 1 or (
        args.checkpoint_every != 1 and not args.checkpointing
    ):
        parser.error(
            "--checkpoint-every requires a positive stride and --checkpointing"
        )
    if args.bench_dev and args.action != "bench":
        parser.error("--bench-dev requires a bench run")
    if args.verify_bench_state and (args.action != "bench" or args.resume):
        parser.error("--verify-bench-state requires a fresh bench run")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if (
        args.round < 1
        or args.steps < 1
        or args.save_every < 1
        or (args.stop_after is not None and not 0 < args.stop_after <= args.steps)
    ):
        parser.error("invalid round or step count")
    if args.action in ("train", "remerge") and args.compute != "native":
        parser.error("use bench for the BF16 control")
    if args.action == "remerge":
        if (
            not args.training_run
            or args.training_run.resolve() == args.out.resolve()
            or args.resume
            or args.stop_after
        ):
            parser.error("remerge needs --training-run and a separate --out directory")
    elif args.training_run:
        parser.error("--training-run is only used by remerge")
    args.out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    started_io = Path("/proc/self/io").read_text()
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    (prepare if args.action == "prepare" else train)(args, tok)
    log(
        args.out / "invocations.jsonl",
        action=args.action,
        round=args.round,
        resume=args.resume,
        stop_after=args.stop_after,
        end_to_end_seconds=time.perf_counter() - started,
        process_io_start=started_io,
        process_io_end=Path("/proc/self/io").read_text(),
        host_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
    )

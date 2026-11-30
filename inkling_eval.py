"""Evaluate the three-pass text model on pinned documents and cached decoding."""

import argparse
import hashlib
import json
import os
import re
import time
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F
import transformers
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer, Inkling2LoopForConditionalGeneration
from transformers.core_model_loading import Inkling2LoopDequantizeExperts


def preserve_release_scales(reader):
    """Run the upstream decoder with the checkpoint's original FP32 scale inputs."""
    upstream = Inkling2LoopDequantizeExperts.convert

    def convert(op, input_dict, source_patterns, target_patterns, **kwargs):
        if source_patterns[2] in input_dict:
            name = kwargs["full_layer_name"]
            match = re.search(
                r"layers\.(\d+)\.mlp\.experts\.(gate_up_proj|down_proj)$", name
            )
            if not match:
                raise ValueError(f"unexpected expert destination {name}")
            layer, projection = match.groups()
            field = "w13_weight" if projection == "gate_up_proj" else "w2_weight"
            prefix = f"model.llm.layers.{layer}.mlp.experts.{field}"
            input_dict = dict(input_dict)
            for pattern, suffix in zip(
                source_patterns[2:], ("_amax", "_outer_scale_denominator"), strict=True
            ):
                loaded = input_dict[pattern]
                device = (loaded[0] if isinstance(loaded, list) else loaded).device
                input_dict[pattern] = reader.get_tensor(prefix + suffix).to(device)
        return upstream(op, input_dict, source_patterns, target_patterns, **kwargs)

    return patch.object(Inkling2LoopDequantizeExperts, "convert", convert)


def load_reference(path, experts_backend="eager"):
    config = AutoConfig.from_pretrained(path, local_files_only=True)
    core = config.text_config
    if (
        core.loop_layer_index_start,
        core.loop_layer_index_end,
        core.loop_num_passes,
    ) != (6, 18, 3):
        raise ValueError("expected fixed Inkling-2-Mini")
    # Transformers' Inkling converter decodes the two expert formats itself.
    # The generic ModelOpt NVFP4 quantizer cannot interpret the mixed checkpoint.
    if hasattr(config, "quantization_config"):
        del config.quantization_config
    shard = Path(path) / "model-00001-of-00001.safetensors"
    with (
        safe_open(str(shard), framework="pt") as reader,
        preserve_release_scales(reader),
        # The WDDM allocator rejects the upstream single 49 GiB warmup.
        # Actual parameters are loaded independently and stay on CUDA.
        patch("transformers.modeling_utils.caching_allocator_warmup", lambda *_: None),
    ):
        model, info = Inkling2LoopForConditionalGeneration.from_pretrained(
            path,
            config=config,
            local_files_only=True,
            dtype=torch.bfloat16,
            device_map={"": "cuda:0"},
            output_loading_info=True,
            attn_implementation="eager",
            experts_implementation=experts_backend,
        )
    problems = {k: list(v) for k, v in info.items() if v}
    if problems:
        raise RuntimeError(f"incomplete reference load: {problems}")
    return model.eval().requires_grad_(False)


# A small, fixed text-prompt regression suite. Each item has two single-token
# answer choices; score their conditional log odds at the same completion prefix.
ITEMS = (
    ("Which is a prime number? A: 21. B: 23.", "B"),
    ("What is the capital of Italy? A: Rome. B: Lyon.", "A"),
    ("Which is larger? A: 0.09. B: 0.1.", "B"),
    ("Which Python value is immutable? A: tuple. B: list.", "A"),
    ("Ice melts when it generally gets A: warmer. B: colder.", "A"),
    ("How many bits are in a byte? A: 4. B: 8.", "B"),
    ("Which planet is closer to the Sun? A: Mercury. B: Mars.", "A"),
    ("Which is a mammal? A: shark. B: dolphin.", "B"),
)


@torch.inference_mode()
def quality(model, tokenizer, data, split):
    manifest = json.loads((data / "manifest.json").read_text())
    documents = manifest[split]["document_ids"]
    rows = np.load(data / f"{split}.npy")
    losses, sample = [], None
    for doc, row in zip(documents, rows, strict=True):
        ids = torch.tensor(row, device="cuda", dtype=torch.long)
        logits = model(input_ids=ids[:-1][None], use_cache=False).logits[0]
        loss = F.cross_entropy(logits.float(), ids[1:], reduction="sum")
        losses.append({"doc": doc, "n": len(row) - 1, "nll_sum": loss.item()})
        if sample is None:
            sample = logits[[0, -1]].cpu().float()
    prompts = []
    for question, answer in ITEMS:
        rendered = (
            tokenizer.apply_chat_template(
                [
                    {
                        "role": "user",
                        "content": question + " Answer with just the letter.",
                    }
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
            + "Answer:"
        )
        prefix = tokenizer.encode(rendered, add_special_tokens=False)
        candidates = [
            tokenizer.encode(rendered + " " + s, add_special_tokens=False)
            for s in ("A", "B")
        ]
        if not all(x[:-1] == prefix for x in candidates):
            raise ValueError("tokenizer changed the common answer prefix")
        ids = torch.tensor([prefix], device="cuda")
        logits = model(input_ids=ids, logits_to_keep=1, use_cache=False).logits[0, -1]
        scores = logits[[x[-1] for x in candidates]].float().tolist()
        prompts.append(
            {
                "expected": answer,
                "predicted": "AB"[int(scores[1] > scores[0])],
                "logit_B_minus_A": scores[1] - scores[0],
            }
        )
    return {
        "nats_per_target": sum(x["nll_sum"] for x in losses)
        / sum(x["n"] for x in losses),
        "documents": losses,
        "prompts": prompts,
        "prompt_accuracy": sum(x["expected"] == x["predicted"] for x in prompts)
        / len(prompts),
        "sample_sha256": hashlib.sha256(sample.numpy().tobytes()).hexdigest(),
    }, sample


@torch.inference_mode()
def generation_trial(model, inputs, output_length):
    torch.cuda.synchronize()
    start = time.perf_counter()
    output = model(input_ids=inputs, use_cache=True, logits_to_keep=1)
    token = output.logits[:, -1].argmax(-1, keepdim=True)
    torch.cuda.synchronize()
    first = time.perf_counter()
    for _ in range(output_length - 1):
        output = model(
            input_ids=token, cache=output.cache, use_cache=True, logits_to_keep=1
        )
        token = output.logits[:, -1].argmax(-1, keepdim=True)
    torch.cuda.synchronize()
    end = time.perf_counter()
    batch, prompt = inputs.shape
    return {
        "batch": batch,
        "prompt_tokens": prompt,
        "new_tokens_per_sequence": output_length,
        "ttft_s": first - start,
        "prefill_tokens_s": inputs.numel() / (first - start),
        "decode_tokens_s": batch * (output_length - 1) / (end - first),
        "end_to_end_s": end - start,
    }


def load_live_adapters(model, base_path, snapshot_path):
    from inkling_model import add_adapters

    # Modern training snapshots also contain Adam state. Map their storages so
    # a live-adapter evaluation only reads the tensors it copies to the GPU.
    saved = torch.load(
        snapshot_path,
        map_location="cpu",
        weights_only=True,
        mmap=zipfile.is_zipfile(snapshot_path),
    )
    if Path(saved["identity"]["base_path"]).resolve() != base_path.resolve():
        raise ValueError("adapter state belongs to a different packed base")
    add_adapters(model)
    if saved["identity"].get("adapter_storage") == "nvfp4":
        from inkling_packed_adapter import PackedAdapters

        ident = saved["identity"]
        packed = PackedAdapters(
            model, ident["seed"], ident["round"], ident["adapter_scales"]
        )
        packed.load(saved["adapters"])
        model._packed_adapters = packed
        return
    trainable = {n: p for n, p in model.named_parameters() if p.requires_grad}
    if trainable.keys() != saved["adapters"].keys():
        raise ValueError("incomplete adapter state")
    with torch.no_grad():
        for name, dest in trainable.items():
            dest.copy_(saved["adapters"][name])


def write_quality(model, tokenizer, data, split, out, **metadata):
    out.mkdir(parents=True, exist_ok=True)
    packed = getattr(model, "_packed_adapters", None)
    if packed is None:
        result, sample = quality(model, tokenizer, data, split)
    else:
        with packed.materialize(False):
            result, sample = quality(model, tokenizer, data, split)
    result.update(metadata, split=split)
    np.save(out / f"{split}-logits.npy", sample.numpy())
    (out / f"{split}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                "state": out.name,
                "split": split,
                "nats_per_target": result["nats_per_target"],
                "prompt_accuracy": result["prompt_accuracy"],
            }
        ),
        flush=True,
    )
    return result


def paired_change(before, after, seed=20261128):
    a, b = before["documents"], after["documents"]
    if [(d["doc"], d["n"]) for d in a] != [(d["doc"], d["n"]) for d in b]:
        raise ValueError(
            "paired statistics require the same documents and target counts"
        )
    delta = np.array([y["nll_sum"] - x["nll_sum"] for x, y in zip(a, b, strict=True)])
    n = np.array([x["n"] for x in a])
    draws = np.random.default_rng(seed).integers(len(a), size=(5000, len(a)))
    ci = np.quantile(delta[draws].sum(1) / n[draws].sum(1), [0.025, 0.975])
    return {
        "nats_after_minus_before": float(delta.sum() / n.sum()),
        "paired_doc_95ci": ci.tolist(),
    }


def save_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def inference_implementation(model, backend):
    root = Path(__file__).resolve().parent
    settings = {
        "backend": backend,
        "transformers": transformers.__version__,
        "cuda": torch.version.cuda,
        "model_class": type(model).__name__,
    }
    precision = torch.get_float32_matmul_precision()
    if precision != "highest":
        settings["float32_matmul_precision"] = precision
    if backend and backend.startswith("native"):
        import inkling_weights
        import native
        from inkling_model import TILE_EPILOGUES, InklingExperts

        experts = [m for m in model.modules() if isinstance(m, InklingExperts)]
        settings.update(
            dispatcher=native._backend,
            fused_unpack=inkling_weights.USE_FUSED_UNPACK,
            fused_row_scale=inkling_weights.USE_FUSED_ROW_SCALE,
            compact_activation=[m.compact_activation for m in experts],
            indexed_decode=[m.indexed_decode for m in experts],
            grouped_products=[m.grouped_products for m in experts],
            fused_combine=[m.fused_combine for m in experts],
            fused_swiglu=[m.fused_swiglu for m in experts],
            segmented_adapter=[m.segmented_adapter for m in experts],
            tiled_adapter=[m.tiled_adapter for m in experts],
        )
        files = [
            "native.py",
            "weights.py",
            "inkling_model.py",
            "inkling_weights.py",
            "build/libnvfp4.so",
        ]
        if getattr(model, "fast_relative_bias", False):
            settings["fast_relative_bias"] = model.fast_relative_bias
            files.append("inkling_relative.py")
        if getattr(model, "message_mix", False):
            settings["message_mix"] = model.message_mix
            files.append("inkling_message.py")
            if model.message_mix == "edges":
                files.extend(("inkling_rms.py", "build/libinkling_ordered_rms.so"))
        if getattr(model, "joined_residual", False):
            settings["joined_residual"] = model.joined_residual
            files.extend(("inkling_residual.py", "build/libinkling_residual.so"))
        if getattr(model, "fused_sink", False):
            settings["fused_sink"] = model.fused_sink
            files.append("inkling_sink.py")
        if getattr(model, "fused_rms", False):
            settings["fused_rms"] = model.fused_rms
            files.append("inkling_rms.py")
            if model.fused_rms in ("ordered", "ordered-edges", "ordered-apply"):
                files.append("build/libinkling_ordered_rms.so")
        if any(m.grouped_products for m in experts):
            from inkling_grouped import grouped_kernel_name

            schedule = grouped_kernel_name()
            if schedule != "cooperative":
                settings["grouped_kernel"] = schedule
            if os.getenv("INKLING_DIRECT_SCALES", "0") == "1":
                settings["direct_scales"] = True
            suffix = "" if schedule == "cooperative" else "-" + schedule
            files += ["inkling_grouped.py", f"build/libinkling_grouped{suffix}.so"]
        if os.getenv("INKLING_FIXED_TILES", "0") == "1" and any(
            m.grouped_products and m.tiled_adapter == "ordered-grad" for m in experts
        ):
            settings["fixed_tiles"] = True
        if any(m.grouped_products and m.gather_input for m in experts):
            settings["gather_input"] = True
            files.append("inkling_combine.py")
        if any(m.grouped_products and m.pack_routed_input for m in experts):
            settings["pack_routed_input"] = True
        if any(getattr(m, "fused_combine", False) == "ordered-dx" for m in experts):
            files.append("build/libinkling_route_grad.so")
        if any(
            m.grouped_products
            and m.fused_swiglu in ("lookup", "lookup-scalar", "lookup-replay")
            for m in experts
        ):
            files.append("inkling_swiglu_lut.py")
        if native._backend in ("hybrid", "cutlass"):
            files += ["cutlass_backend.py", "build/libcutlass_fp4.so"]
        if any(
            m.grouped_products and m.tiled_adapter in TILE_EPILOGUES for m in experts
        ):
            files.append("inkling_tile_epilogue.py")
        if any(
            m.grouped_products
            and m.tiled_adapter
            in (
                "pointer",
                "pointer-grad",
                "pointer-meta",
                "pointer-layout",
                "stream-grad",
                "ordered-grad",
            )
            for m in experts
        ):
            files.append("inkling_pointer.py")
        if any(
            m.grouped_products and m.tiled_adapter in ("device", "stream-grad")
            for m in experts
        ):
            files.append("inkling_device_adapter.py")
        if any(
            m.grouped_products and (m.segmented_adapter or m.tiled_adapter == "device")
            for m in experts
        ):
            files.append("inkling_adapter.py")
        if any(m.grouped_products and m.fused_combine for m in experts):
            files.append("inkling_combine.py")
        if (
            inkling_weights.USE_FUSED_UNPACK
            or inkling_weights.USE_FUSED_ROW_SCALE
            or any(m.grouped_products and m.fused_swiglu is True for m in experts)
        ):
            files.append("build/libinkling_unpack.so")
        settings["sha256"] = {
            f: hashlib.sha256((root / f).read_bytes()).hexdigest() for f in files
        }
    return settings


def benchmark_inference(model, data, out, repeats=3, sample_sha=None, backend=None):
    if repeats < 2:
        raise ValueError("at least two timed repeats required")
    rows = np.load(data / "dev.npy")
    target = out / "inference.json"
    signature = {
        "sample_sha256": sample_sha,
        "torch": str(torch.__version__),
        "device": torch.cuda.get_device_name(),
        "repeats": repeats,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "benchmark_inputs_sha256": hashlib.sha256(rows[:2, :-1].tobytes()).hexdigest(),
        "implementation": inference_implementation(model, backend),
    }
    identity = out / "inference-settings.json"
    resume = (
        sample_sha is not None
        and backend is not None
        and identity.exists()
        and json.loads(identity.read_text()) == signature
    )
    trials = json.loads(target.read_text()) if resume and target.exists() else []
    if not resume:
        # Discard stale trials before committing their new identity. A process
        # interrupted between these writes can only resume an empty trial list.
        save_json(target, [])
        save_json(identity, signature)
    for batch in (1, 2):
        for length in (512, 2048):
            done = sum(
                t["batch"] == batch
                and t["prompt_tokens"] == length
                and "error" not in t
                for t in trials
            )
            if done == repeats:
                continue
            prompts = torch.tensor(
                [np.tile(row[:-1], 4)[:length].tolist() for row in rows[:batch]],
                dtype=torch.long,
                device="cuda",
            )
            try:
                generation_trial(model, prompts, 2)
                for idx in range(done, repeats):
                    torch.cuda.reset_peak_memory_stats()
                    trial = generation_trial(model, prompts, 128)
                    trial["peak_torch_allocated_bytes"] = (
                        torch.cuda.max_memory_allocated()
                    )
                    trial["repeat"] = idx + 1
                    trials.append(trial)
                    save_json(target, trials)
            except torch.OutOfMemoryError as exc:
                trials.append(
                    {"batch": batch, "prompt_tokens": length, "error": str(exc)}
                )
                save_json(target, trials)
            torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--split", choices=("dev", "test", "confirmation"), default="dev"
    )
    parser.add_argument("--bench", action="store_true")
    parser.add_argument(
        "--reference-experts", choices=("eager", "grouped_mm"), default="eager"
    )
    parser.add_argument("--packed", action="store_true")
    parser.add_argument(
        "--adapters",
        type=Path,
        help="saved pre-merge training state for this packed base",
    )
    parser.add_argument(
        "--verify-against",
        type=Path,
        help="compare against an earlier evaluation of identical weights",
    )
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(20261128)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    start = time.perf_counter()
    if args.packed:
        from inkling_model import load_packed

        model, _ = load_packed(args.model)
        backend = "native-nvfp4"
        if args.adapters:
            load_live_adapters(model, args.model, args.adapters)
            backend += "-live-lora"
    else:
        if args.adapters:
            parser.error("--adapters requires --packed")
        model = load_reference(args.model, args.reference_experts)
        backend = "transformers-decoded-release-bf16-" + args.reference_experts
    torch.cuda.synchronize()
    load_time = time.perf_counter() - start
    report = write_quality(
        model,
        tokenizer,
        args.data,
        args.split,
        args.out,
        process_load_s=load_time,
        backend=backend,
    )
    if args.verify_against:
        previous = json.loads((args.verify_against / f"{args.split}.json").read_text())
        if (
            report["documents"] != previous["documents"]
            or report["prompts"] != previous["prompts"]
            or report["sample_sha256"] != previous["sample_sha256"]
        ):
            raise RuntimeError(
                "fresh-process reload changed reference logits, losses or prompt scores"
            )
    if args.bench:
        benchmark_inference(
            model, args.data, args.out, args.repeats, report["sample_sha256"], backend
        )


if __name__ == "__main__":
    main()

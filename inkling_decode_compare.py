"""Compare prefill and cached decode on identical packed weights and inputs."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from statistics import median

import numpy as np
import torch

from inkling_eval import generation_trial, load_live_adapters
from inkling_model import InklingExperts, load_packed


def select(model, enabled, feature="indexed", recipe=None):
    if feature == "rank-training":
        from inkling_rms import set_fused_rms

        set_fused_rms(model, recipe["fused_rms"] if enabled else "ordered-edges")
        os.environ["INKLING_DENSE_SCALES"] = recipe["dense_scales"] if enabled else "0"
        return
    if feature == "short-conv":
        from inkling_short_conv import set_short_conv

        set_short_conv(model, recipe["short_conv"] if enabled else None)
        return
    if feature == "grouped-row-gain":
        import inkling_weights

        inkling_weights.USE_REGISTER_PACK = enabled and recipe["register_pack"]
        os.environ["INKLING_GROUPED_KERNEL"] = (
            recipe["grouped_kernel"] if enabled else "cooperative"
        )
        return
    if feature == "gate-projection":
        from inkling_message import set_message_mix

        set_message_mix(model, recipe["message_mix"] if enabled else "native-joined")
        return
    if feature == "relative-sink":
        from inkling_sink import set_sink_attention

        set_sink_attention(model, "relative-kv" if enabled else "compact-kv")
        return
    if feature == "scale-recipe":
        from inkling_message import set_message_mix

        set_message_mix(model, recipe["message_mix"] if enabled else "strided")
        for flag in ("INKLING_DIRECT_SCALES", "INKLING_FIXED_TILES"):
            os.environ[flag] = recipe[flag] if enabled else "0"
        # Head clipping is enabled only on gradient-recording training calls.
        return
    if feature in ("expert-recipe", "wgrad-recipe"):
        from inkling_message import set_message_mix

        os.environ["INKLING_GROUPED_KERNEL"] = (
            recipe["grouped_kernel"] if enabled else "cooperative"
        )
        set_message_mix(model, recipe["message_mix"] if enabled else False)
        if feature == "wgrad-recipe":
            from inkling_sink import set_sink_attention

            set_sink_attention(model, recipe["fused_sink"] if enabled else "ordered-kv")
        for layer in model.modules():
            if isinstance(layer, InklingExperts):
                layer.tiled_adapter = (
                    recipe["tiled_adapter"]
                    if enabled
                    else (
                        "pointer-layout"
                        if feature == "wgrad-recipe"
                        else "pointer-grad"
                    )
                )
                layer.fused_combine = (
                    recipe["fused_combine"]
                    if enabled
                    else ("ordered-dx" if feature == "wgrad-recipe" else "ordered")
                )
                layer.gather_input = enabled and recipe.get("gather_input", False)
                layer.pack_routed_input = enabled and recipe["pack_routed_input"]
        return
    if feature == "residual-recipe":
        from inkling_message import set_message_mix
        from inkling_relative import set_relative_bias
        from inkling_residual import set_joined_residual
        from inkling_sink import set_sink_attention

        set_joined_residual(model, recipe["joined_residual"] if enabled else False)
        set_message_mix(model, recipe["message_mix"] if enabled else False)
        set_relative_bias(model, recipe["fast_relative_bias"] if enabled else True)
        set_sink_attention(model, recipe["fused_sink"] if enabled else True)
        return
    if feature.startswith("residual-"):
        from inkling_residual import set_joined_residual

        mode = feature.removeprefix("residual-")
        set_joined_residual(model, mode if enabled else False)
        return
    if feature == "message-mix":
        from inkling_message import set_message_mix

        set_message_mix(model, enabled)
        return
    if feature == "sink":
        from inkling_sink import set_sink_attention

        set_sink_attention(model, enabled)
        return
    if feature == "routing-rms":
        select(model, enabled, "ordered-edges")
        select(model, enabled, "routing")
        return
    if feature in ("rms", "ordered-rms", "ordered-edges", "ordered-apply"):
        from inkling_rms import set_fused_rms

        mode = {
            "rms": True,
            "ordered-rms": "ordered",
            "ordered-edges": "ordered-edges",
            "ordered-apply": "ordered-apply",
        }[feature]
        set_fused_rms(model, mode if enabled else False)
        return
    if feature == "relative":
        from inkling_relative import set_relative_bias

        set_relative_bias(model, enabled)
        return
    for layer in model.modules():
        if isinstance(layer, InklingExperts):
            if feature in ("pointer", "pointer-grad"):
                if not layer.grouped_products:
                    raise ValueError(
                        "pointer comparison requires grouped expert products"
                    )
                layer.tiled_adapter = feature if enabled else "serial"
            elif feature == "routing":
                if not layer.grouped_products:
                    raise ValueError(
                        "routing comparison requires INKLING_GROUPED_EXPERTS=1"
                    )
                layer.tiled_adapter = "epilogue" if enabled else "compact"
                layer.fused_combine = "ordered" if enabled else False
            elif feature in ("lookup", "lookup-scalar", "lookup-replay"):
                if not layer.grouped_products:
                    raise ValueError(
                        "lookup comparison requires INKLING_GROUPED_EXPERTS=1 for both runs"
                    )
                layer.fused_swiglu = feature if enabled else False
            elif feature == "indexed":
                layer.indexed_decode = enabled
            else:
                layer.grouped_products = enabled


@torch.inference_mode()
def cached_logits(model, prompt, continuation):
    result = model(input_ids=prompt, use_cache=True, logits_to_keep=1)
    samples = [result.logits[:, -1].float().cpu()]
    for token in continuation.unbind(1):
        result = model(
            input_ids=token[:, None],
            cache=result.cache,
            use_cache=True,
            logits_to_keep=1,
        )
        samples.append(result.logits[:, -1].float().cpu())
    return torch.stack(samples)


def compare(args):
    model, _ = load_packed(args.model)
    if args.adapters:
        load_live_adapters(model, args.model, args.adapters)
    rows = np.load(args.data / "dev.npy")
    prompt = torch.tensor(rows[: args.batch, :-1], device="cuda", dtype=torch.long)
    if args.prompt_tokens is not None:
        if args.prompt_tokens % prompt.size(1):
            raise ValueError(
                "benchmark length must be a multiple of the prepared prompt"
            )
        prompt = prompt.repeat(1, args.prompt_tokens // prompt.size(1))
    continuation = torch.tensor(
        rows[args.batch : 2 * args.batch, :8], device="cuda", dtype=torch.long
    )
    recipe = (
        {
            k: getattr(model, k)
            for k in (
                "joined_residual",
                "message_mix",
                "fast_relative_bias",
                "fused_sink",
            )
        }
        if args.feature == "residual-recipe"
        else None
    )
    if args.feature == "rank-training":
        recipe = {
            "fused_rms": os.environ.get("INKLING_FUSED_RMS", "ordered-apply"),
            "dense_scales": os.environ.get("INKLING_DENSE_SCALES", "0"),
        }
    if args.feature == "short-conv":
        recipe = {"short_conv": os.getenv("INKLING_SHORT_CONV", "dx")}
    if args.feature == "grouped-row-gain":
        experts = [m for m in model.modules() if isinstance(m, InklingExperts)]
        if not experts or any(not m.grouped_products for m in experts):
            raise ValueError("row-gain comparison requires grouped expert products")
        from inkling_grouped import grouped_kernel_name
        from inkling_weights import USE_REGISTER_PACK

        if grouped_kernel_name() != "row-gain":
            raise ValueError(
                "select INKLING_GROUPED_KERNEL=row-gain to compare the fused epilogue"
            )
        recipe = {
            "grouped_kernel": grouped_kernel_name(),
            "register_pack": USE_REGISTER_PACK,
        }
    if args.feature == "gate-projection":
        recipe = {"message_mix": model.message_mix}
    if args.feature == "scale-recipe":
        recipe = {
            "message_mix": model.message_mix,
            "fused_head_clip": model.fused_head_clip,
            **{
                k: os.getenv(k, "0")
                for k in ("INKLING_DIRECT_SCALES", "INKLING_FIXED_TILES")
            },
        }
    if args.feature in ("expert-recipe", "wgrad-recipe"):
        experts = [m for m in model.modules() if isinstance(m, InklingExperts)]
        if not experts or any(not m.grouped_products for m in experts):
            raise ValueError("expert recipe comparison requires grouped products")
        from inkling_grouped import grouped_kernel_name

        recipe = {
            "message_mix": model.message_mix,
            "grouped_kernel": grouped_kernel_name(),
        }
        if args.feature == "wgrad-recipe":
            recipe["fused_sink"] = model.fused_sink
        for name in (
            "tiled_adapter",
            "fused_combine",
            "pack_routed_input",
            "gather_input",
        ):
            values = {getattr(m, name) for m in experts}
            if len(values) != 1:
                raise ValueError("expected uniform expert backend settings")
            recipe[name] = values.pop()
    outputs, trials = {}, []
    for enabled in (False, True):
        select(model, enabled, args.feature, recipe)
        outputs[enabled] = cached_logits(model, prompt, continuation)
        if not args.parity_only:
            generation_trial(model, prompt, 2)
    a, b = outputs[False], outputs[True]
    checks = {
        "max_abs": (b - a).abs().max().item(),
        "relative_l2": ((b - a).norm() / a.norm()).item(),
        "all_top1_equal": torch.equal(a.argmax(-1), b.argmax(-1)),
        "identical_logits": torch.equal(a, b),
        "positions_per_sequence": a.size(0),
        "logits_compared": a.numel(),
    }
    if recipe is not None:
        checks["candidate_recipe"] = recipe
    exact_required = args.feature in (
        "pointer",
        "pointer-grad",
        "routing",
        "ordered-rms",
        "ordered-edges",
        "ordered-apply",
        "routing-rms",
        "sink",
        "residual-mix",
        "residual-block",
        "residual-direct",
        "residual-reuse",
        "residual-recipe",
        "expert-recipe",
        "wgrad-recipe",
        "scale-recipe",
        "relative-sink",
        "gate-projection",
        "grouped-row-gain",
        "short-conv",
        "rank-training",
        "message-mix",
    )
    mismatch = (
        (exact_required and not checks["identical_logits"])
        or not checks["all_top1_equal"]
        or checks["relative_l2"] > 0.01
    )
    if args.parity_only or mismatch:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(checks, indent=2) + "\n")
        if mismatch:
            raise RuntimeError(f"{args.feature} changed sampled logits")
        return
    for repeat in range(args.repeats):
        for enabled in (False, True) if repeat % 2 == 0 else (True, False):
            select(model, enabled, args.feature, recipe)
            row = generation_trial(model, prompt, args.new_tokens)
            trials.append({**row, args.feature: enabled, "repeat": repeat + 1})
            print(json.dumps(trials[-1]), flush=True)
    speed = {
        enabled: median(
            row["decode_tokens_s"] for row in trials if row[args.feature] == enabled
        )
        for enabled in (False, True)
    }
    report = {
        "batch": args.batch,
        "prompt_tokens": prompt.shape[1],
        "feature": args.feature,
        "new_tokens": args.new_tokens,
        "checkpoint_manifest_sha256": hashlib.sha256(
            (args.model / "packed.json").read_bytes()
        ).hexdigest(),
        "prompt_ids_sha256": hashlib.sha256(prompt.cpu().numpy().tobytes()).hexdigest(),
        "correctness": checks,
        "trials": trials,
        "median_decode_tokens_s": {
            "eager" if args.feature not in ("grouped", "indexed") else "padded": speed[
                False
            ],
            args.feature: speed[True],
        },
        "median_decode_speedup": speed[True] / speed[False],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "data", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--batch", type=int, choices=(1, 2), default=1)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument(
        "--feature",
        choices=(
            "indexed",
            "grouped",
            "pointer",
            "pointer-grad",
            "relative",
            "rms",
            "ordered-rms",
            "ordered-edges",
            "ordered-apply",
            "sink",
            "residual-mix",
            "residual-block",
            "residual-direct",
            "residual-reuse",
            "residual-recipe",
            "expert-recipe",
            "wgrad-recipe",
            "scale-recipe",
            "relative-sink",
            "gate-projection",
            "grouped-row-gain",
            "short-conv",
            "rank-training",
            "message-mix",
            "routing",
            "routing-rms",
            "lookup",
            "lookup-scalar",
            "lookup-replay",
        ),
        default="indexed",
    )
    p.add_argument("--new-tokens", type=int, default=128)
    p.add_argument("--prompt-tokens", type=int, choices=(512, 2048))
    p.add_argument(
        "--adapters",
        type=Path,
        help="trained adapters belonging to the specified packed base",
    )
    p.add_argument(
        "--parity-only",
        action="store_true",
        help="only compare logits on identical weights",
    )
    args = p.parse_args()
    if args.repeats < 2 or args.new_tokens < 2:
        p.error("at least two timed trials and two output tokens are required")
    compare(args)

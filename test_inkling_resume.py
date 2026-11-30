"""Exercise uninterrupted and fresh-process resumed updates on a reduced Inkling."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from transformers import AutoTokenizer

from inkling_model import (
    add_adapters,
    convert_experts,
    convert_linears,
    convert_rest,
    load_packed,
    save_packed,
)
from inkling_train import checkpoint_training_regions, one_update, restore, snapshot
from test_inkling import reduced_model


def worker(
    path,
    resumed,
    regions=False,
    checkpoint_every=0,
    loss_chunk_rows=0,
    adapter_storage="bf16",
):
    torch.use_deterministic_algorithms(True)
    net, _ = load_packed(path / "packed")
    torch.manual_seed(128)
    add_adapters(net)
    if regions:
        checkpoint_training_regions(net, regions)
    elif checkpoint_every:
        net.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        for i, layer in enumerate(net.model.layers):
            layer.gradient_checkpointing = i % checkpoint_every == 0
    if os.getenv("INKLING_SHORT_CONV_DX") == "1":
        from inkling_short_conv import enable_short_conv_dx

        enable_short_conv_dx(net)
    net.train()
    opt = torch.optim.AdamW(
        [p for p in net.parameters() if p.requires_grad], lr=1e-4, fused=True
    )
    if adapter_storage == "nvfp4":
        from inkling_packed_adapter import PackedAdamW, PackedAdapters

        del opt
        net._packed_adapters = PackedAdapters(net, 128, 1, kernel="fused")
        opt = PackedAdamW(net._packed_adapters, 1e-4, False)
    data = np.load(path / "tokens.npy")
    identity = {"fixture": "reduced Inkling", "seed": 128}
    if resumed:
        assert restore(path / "step1.pt", net, opt, identity) == 1
    else:
        one_update(net, opt, data, 0, 2, loss_chunk_rows)
        snapshot(path / "step1.pt", net, opt, 1, identity)
    loss = one_update(net, opt, data, 4, 2, loss_chunk_rows)
    target = path / ("resumed.pt" if resumed else "uninterrupted.pt")
    snapshot(target, net, opt, 2, identity)
    print("next loss", loss.item(), flush=True)


def compare(a, b):
    if isinstance(a, torch.Tensor):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key, val in a.items():
            compare(val, b[key])
    elif isinstance(a, (tuple, list)):
        for x, y in zip(a, b, strict=True):
            compare(x, y)
    else:
        assert a == b


def main(
    model_dir,
    out,
    regions=False,
    checkpoint_every=0,
    loss_chunk_rows=0,
    adapter_storage="bf16",
):
    with TemporaryDirectory() as folder:
        root = Path(folder)
        net = reduced_model(model_dir)
        convert_experts(net, 0, 24)
        convert_linears(net)
        dtypes = convert_rest(net)
        save_packed(
            net, dtypes, AutoTokenizer.from_pretrained(model_dir), root / "packed"
        )
        del net
        np.save(
            root / "tokens.npy",
            np.random.default_rng(2).integers(0, 256, (8, 513), dtype=np.int32),
        )
        torch.cuda.empty_cache()
        for mode in ("first", "resume"):
            command = [sys.executable, __file__, "--worker", mode, "--dir", str(root)]
            command.extend(("--adapter-storage", adapter_storage))
            if not torch.utils.deterministic.fill_uninitialized_memory:
                command.append("--skip-empty-fill")
            if regions:
                command.append("--checkpoint-regions")
                if isinstance(regions, str) and regions != "all":
                    command.append(regions)
            command.extend(
                (
                    "--checkpoint-every",
                    str(checkpoint_every),
                    "--loss-chunk-rows",
                    str(loss_chunk_rows),
                )
            )
            subprocess.run(
                command,
                check=True,
            )
        a, b = [
            torch.load(root / f"{name}.pt", map_location="cpu", weights_only=True)
            for name in ("uninterrupted", "resumed")
        ]
        compare(a, b)
        report = {
            "fixture": "24 physical layers, 3 passes, reduced width, 4 experts",
            "fresh_process": True,
            "checkpoint_regions": regions,
            "checkpoint_every": checkpoint_every,
            "loss_chunk_rows": loss_chunk_rows,
            "backend_environment": {
                k: os.environ[k]
                for k in (
                    "INKLING_GROUPED_EXPERTS",
                    "INKLING_TILED_ADAPTER",
                    "INKLING_FUSED_SWIGLU",
                    "INKLING_FUSED_COMBINE",
                    "INKLING_GATHER_INPUT",
                    "INKLING_PACK_ROUTED_INPUT",
                    "INKLING_HEAD_LOSS",
                    "INKLING_GROUPED_KERNEL",
                    "INKLING_REGISTER_PACK",
                    "INKLING_FUSED_RMS",
                    "INKLING_FUSED_SINK",
                    "INKLING_JOINED_RESIDUAL",
                    "INKLING_MESSAGE_MIX",
                    "INKLING_HEAD_CLIP",
                    "INKLING_ROUTER_GATHER",
                    "INKLING_RANK_TILES",
                    "INKLING_ROUTE_ORDER",
                    "INKLING_DYNAMIC_TAPS",
                    "INKLING_NORM_CAST",
                    "INKLING_DENSE_SCALES",
                    "INKLING_HEAD_CUTLASS",
                    "INKLING_GATHER_PACK",
                    "INKLING_OUTPUT_GATE",
                    "INKLING_JOIN_EXPERT_DX",
                    "INKLING_FIXED_TILES",
                    "INKLING_DIRECT_SCALES",
                    "INKLING_FUSED_ROW_SCALE",
                    "INKLING_COMPACT_EXPERT_ACTIVATION",
                    "INKLING_SHORT_CONV_DX",
                    "INKLING_SHORT_CONV",
                    "INKLING_RELATIVE_BIAS",
                    "INKLING_NATIVE_TRANSPOSE",
                )
                if k in os.environ
            },
            "fill_uninitialized_memory": torch.utils.deterministic.fill_uninitialized_memory,
            "update_positions": 2048,
            "optimizer_step": a["step"],
            "adapter_storage": adapter_storage,
            "exact_adapter_tensors": len(a["adapters"]),
            "optimizer_and_rng_bitwise_equal": True,
        }
        out.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--skip-empty-fill", action="store_true")
    p.add_argument("--worker", choices=("first", "resume"))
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
    p.add_argument("--checkpoint-every", type=int, default=0)
    p.add_argument("--loss-chunk-rows", type=int, default=0)
    p.add_argument("--dir", type=Path)
    p.add_argument("--adapter-storage", choices=("bf16", "nvfp4"), default="bf16")
    args = p.parse_args()
    if args.skip_empty_fill:
        torch.utils.deterministic.fill_uninitialized_memory = False
    if args.worker:
        worker(
            args.dir,
            args.worker == "resume",
            args.checkpoint_regions,
            args.checkpoint_every,
            args.loss_chunk_rows,
            args.adapter_storage,
        )
    else:
        main(
            args.model,
            args.out,
            args.checkpoint_regions,
            args.checkpoint_every,
            args.loss_chunk_rows,
            args.adapter_storage,
        )

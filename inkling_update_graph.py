"""Capture and replay the full fixed-shape Inkling training update on distinct batches."""

import argparse
import gc
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from inkling_model import add_adapters, load_packed
from inkling_short_conv import enable_short_conv_dx
from inkling_train import (
    checkpoint_training_regions,
    chunked_training_loss,
    update_signature,
)


def experiment(args, report):
    torch.use_deterministic_algorithms(True)
    budget = float(os.getenv("INKLING_CUDA_BUDGET_GIB", "84"))
    torch.cuda.set_per_process_memory_fraction(
        budget * 2**30 / torch.cuda.get_device_properties(0).total_memory
    )
    model, _ = load_packed(args.model)
    torch.manual_seed(20261129)
    add_adapters(model)
    if os.environ.get("INKLING_SHORT_CONV_DX") == "1":
        enable_short_conv_dx(model)
    model.train()
    if args.checkpoint_regions != "none":
        checkpoint_training_regions(model, args.checkpoint_regions)
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=1e-4,
        capturable=True,
        fused=True,
    )
    rows = np.load(args.data / "train.npy", mmap_mode="r")
    if args.steps < 3 or 4 * args.steps > len(rows):
        raise ValueError(
            "expected at least three updates and sufficient training sequences"
        )
    batches = torch.tensor(
        rows[: 4 * args.steps], dtype=torch.long, device="cuda"
    ).reshape(args.steps, 4, 513)
    ids = torch.empty((4, 512), device="cuda", dtype=torch.long)
    targets = torch.empty(2048, device="cuda", dtype=torch.long)

    def copy_batch(i):
        ids.copy_(batches[i, :, :-1])
        targets.view(4, 512).copy_(batches[i, :, 1:])

    def update():
        loss = chunked_training_loss(model, ids, targets, 256)
        (loss * 1.0).backward()
        opt.step()
        return loss.detach()

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    report.update(
        checkpoint_regions=args.checkpoint_regions,
        fixed_tiles=os.getenv("INKLING_FIXED_TILES", "0") == "1",
        budget_gib=budget,
        rows_per_batch=4,
        positions_per_update=2048,
        updates=[],
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)

    def save(stage):
        report["stage"] = stage
        args.out.write_text(json.dumps(report, indent=2) + "\n")

    with torch.cuda.stream(stream):
        wall_start = time.perf_counter()
        save("warmup")
        copy_batch(0)
        loss = update()
        stream.synchronize()
        report["updates"].append({"step": 1, "loss": loss.item()})
        opt.zero_grad(set_to_none=True)
        del loss
        gc.collect()
        torch.cuda.empty_cache()
        copy_batch(1)
        stream.synchronize()
        save("capture")
        graph = torch.cuda.CUDAGraph()
        start = time.perf_counter()
        with torch.cuda.graph(graph, stream=stream):
            loss = update()
        report["capture_s"] = time.perf_counter() - start
        for i in range(1, args.steps):
            save("replay")
            start = time.perf_counter()
            copy_batch(i)
            graph.replay()
            stream.synchronize()
            elapsed = time.perf_counter() - start
            report["updates"].append(
                {"step": i + 1, "loss": loss.item(), "seconds": elapsed}
            )
        report["warmup_capture_and_updates_seconds"] = time.perf_counter() - wall_start
        timed = [u["seconds"] for u in report["updates"] if u["step"] > 2]
        report["warm_predicted_tokens_per_second"] = len(timed) * 2048 / sum(timed)
        report["state"] = update_signature(model, opt, loss)
        report["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        if args.reference:
            compare_eager(report, args.reference)
        save("complete")


def compare_eager(report, reference):
    rows = [
        json.loads(line)
        for line in (reference / "updates.jsonl").read_text().splitlines()
    ]
    reference_updates = [(r["step"], r["loss"]) for r in rows if r["stage"] == "update"]
    replay_updates = [(r["step"], r["loss"]) for r in report["updates"]]
    report["matches_eager"] = {
        "updates": reference_updates == replay_updates,
        "state": report["state"]
        == json.loads((reference / "bench-state.json").read_text()),
    }
    if not all(report["matches_eager"].values()):
        raise RuntimeError("CUDA graph replay diverged from the supplied eager run")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "data", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument(
        "--reference",
        type=Path,
        help="fresh eager benchmark directory with the same update count",
    )
    p.add_argument(
        "--checkpoint-regions", choices=("none", "residuals"), default="residuals"
    )
    p.add_argument("--steps", type=int, default=5)
    args = p.parse_args()
    report = {}
    try:
        experiment(args, report)
    except RuntimeError as exc:
        report["error"] = str(exc)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n")
        raise

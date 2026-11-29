"""Measure process-cold and cache-warm checkpoint loading in isolated workers."""

import argparse
import hashlib
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

import torch

from inkling_eval import load_reference
from inkling_model import load_packed


def proc_io():
    return {
        k: int(v)
        for k, v in (
            line.split(":") for line in Path("/proc/self/io").read_text().splitlines()
        )
    }


def worker(args):
    weights = sorted(args.model.glob("*.pt" if args.packed else "model-*.safetensors"))
    if not weights:
        raise FileNotFoundError("no checkpoint shards")
    if args.worker == "cold":
        for path in weights:
            with path.open("rb") as f:
                os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    torch.cuda.init()
    torch.cuda.synchronize()
    start_io = proc_io()
    t = time.perf_counter()
    model = load_packed(args.model)[0] if args.packed else load_reference(args.model)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - t
    end_io = proc_io()
    with torch.inference_mode():
        logits = model(
            torch.tensor([[8, 16, 32, 64]], device="cuda"),
            use_cache=False,
            logits_to_keep=1,
        ).logits
    row = {
        "load": args.worker,
        "elapsed_s": seconds,
        "prefetch_next_shard": args.packed
        and os.getenv("INKLING_PREFETCH_SHARD", "0") == "1",
        "mmap_load": args.packed and os.getenv("INKLING_MMAP_LOAD", "0") == "1",
        "sentinel_logits_sha256": hashlib.sha256(
            logits.float().cpu().numpy().tobytes()
        ).hexdigest(),
        "weight_file_bytes": sum(p.stat().st_size for p in weights),
        "host_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        * 1024,
        "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "proc_read_bytes": end_io["read_bytes"] - start_io["read_bytes"],
        "proc_read_chars": end_io["rchar"] - start_io["rchar"],
        "sentinel_top_token": logits.argmax(-1).item(),
        "cold_policy": "per-weight POSIX_FADV_DONTNEED hint"
        if args.worker == "cold"
        else "no eviction hint",
        "source_placement": str(args.model),
        "cpu_offload_modules": 0,
    }
    (args.out / f"{args.worker}.json").write_text(json.dumps(row, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--packed", action="store_true")
    p.add_argument("--worker", choices=("cold", "warm"))
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.worker:
        worker(args)
    else:
        for kind in ("cold", "warm"):
            subprocess.run(
                [sys.executable, __file__, *sys.argv[1:], "--worker", kind], check=True
            )
        a, b = [
            json.loads((args.out / f"{n}.json").read_text()) for n in ("cold", "warm")
        ]
        if a["sentinel_logits_sha256"] != b["sentinel_logits_sha256"]:
            raise RuntimeError("warm reload disagrees with first load")
        print(json.dumps({"cold_s": a["elapsed_s"], "warm_s": b["elapsed_s"]}))

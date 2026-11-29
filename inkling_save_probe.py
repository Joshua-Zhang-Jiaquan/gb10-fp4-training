"""Measure packed checkpoint writes and verify every reloaded master on the same filesystem."""

import argparse
import hashlib
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from transformers import AutoTokenizer

from inkling_infra import proc_io
from inkling_model import load_packed, save_packed


def sentinel(model):
    with torch.inference_mode():
        logits = model(
            torch.tensor([[8, 16, 32, 64]], device="cuda"),
            use_cache=False,
            logits_to_keep=1,
        ).logits
    return hashlib.sha256(logits.float().cpu().numpy().tobytes()).hexdigest()


def save_worker(source, dest, pipeline):
    model, dtypes = load_packed(source)
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    signature = sentinel(model)
    torch.cuda.synchronize()
    start_io = proc_io()
    start = time.perf_counter()
    save_packed(model, dtypes, tokenizer, dest)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    end_io = proc_io()
    return {
        "pipelined": pipeline,
        "save_seconds": elapsed,
        "sentinel": signature,
        "process_write_bytes": end_io["write_bytes"] - start_io["write_bytes"],
        "host_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        * 1024,
    }


def verify_worker(source, dest):
    manifest = json.loads((source / "packed.json").read_text())
    if manifest != json.loads((dest / "packed.json").read_text()):
        raise ValueError("packed manifests differ")
    files = {p.name for p in source.glob("*.pt")}
    if files != {p.name for p in dest.glob("*.pt")}:
        raise ValueError("saved shard set differs")
    tensors = 0
    checked_bytes = 0
    for name in sorted(files):
        a, b = (
            torch.load(p / name, map_location="cpu", weights_only=True, mmap=True)
            for p in (source, dest)
        )
        if a.keys() != b.keys():
            raise ValueError(f"state keys differ in {name}")
        for key, x in a.items():
            y = b[key]
            if (
                x.shape != y.shape
                or x.dtype != y.dtype
                or not torch.equal(
                    x.reshape(-1).view(torch.uint8), y.reshape(-1).view(torch.uint8)
                )
            ):
                raise ValueError(f"packed tensor differs in {name} {key}")
            tensors += 1
            checked_bytes += x.numel() * x.element_size()
            del x, y
        del a, b
    model, _ = load_packed(dest)
    return {
        "shards": len(files),
        "tensors_checked": tensors,
        "tensor_bytes_checked": checked_bytes,
        "sentinel": sentinel(model),
    }


def isolated_worker(args, action, dest, env):
    cmd = [
        sys.executable,
        __file__,
        "--model",
        str(args.model),
        "--out",
        str(args.out),
        "--worker",
        action,
        "--dest",
        str(dest),
    ]
    return json.loads(subprocess.check_output(cmd, env=env, text=True).splitlines()[-1])


def run(args):
    args.out.mkdir(parents=True, exist_ok=True)
    results = []
    for enabled in (False, True, True, False):
        with TemporaryDirectory(dir=args.out) as scratch:
            dest = Path(scratch) / "packed"
            env = {**os.environ, "INKLING_PIPELINED_SAVE": str(int(enabled))}

            save = isolated_worker(args, "save", dest, env)
            verification = isolated_worker(args, "verify", dest, env)
            if save["sentinel"] != verification["sentinel"]:
                raise ValueError("fresh-process save/reload changed sentinel logits")
            result = {**save, "reload": verification}
            results.append(result)
            tmp = args.out / "save-results.tmp"
            tmp.write_text(json.dumps(results, indent=2) + "\n")
            tmp.replace(args.out / "save-results.json")
            print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--worker", choices=("save", "verify"))
    parser.add_argument("--dest", type=Path)
    args = parser.parse_args()
    if args.worker == "save":
        print(
            json.dumps(
                save_worker(
                    args.model, args.dest, os.getenv("INKLING_PIPELINED_SAVE") == "1"
                )
            )
        )
    elif args.worker == "verify":
        print(json.dumps(verify_worker(args.model, args.dest)))
    else:
        run(args)

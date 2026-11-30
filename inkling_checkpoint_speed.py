"""Alternate two standalone checkpoints on the same 512-token generation workload."""

import argparse
import gc
import hashlib
import json
from pathlib import Path
from statistics import median

import numpy as np
import torch

from inkling_eval import generation_trial
from inkling_model import load_packed


@torch.inference_mode()
def compare(initial, final, data, repeats):
    row = np.load(data / "dev.npy", mmap_mode="r")[0, :-1]
    inputs = torch.tensor(row, device="cuda", dtype=torch.long)[None]
    if inputs.size(1) != 512:
        raise ValueError("comparison requires the 512-token development workload")
    trials, sentinel = [], {}
    for i in range(repeats):
        order = (("initial", initial), ("final", final))
        for label, path in order if i % 2 == 0 else reversed(order):
            model, _ = load_packed(path)
            sample = model(inputs, use_cache=False).logits[0, [0, -1]].float().cpu()
            digest = hashlib.sha256(sample.numpy().tobytes()).hexdigest()
            if sentinel.setdefault(label, digest) != digest:
                raise RuntimeError(f"{label} changed across reloads")
            generation_trial(model, inputs, 2)
            result = generation_trial(model, inputs, 128)
            trials.append(dict(result, checkpoint=label, repeat=i + 1))
            print(json.dumps(trials[-1]), flush=True)
            del model
            gc.collect()
            torch.cuda.empty_cache()
    fields = ("ttft_s", "prefill_tokens_s", "decode_tokens_s", "end_to_end_s")
    return {
        "prompt_sha256": hashlib.sha256(row.tobytes()).hexdigest(),
        "sentinel_sha256": sentinel,
        "trials": trials,
        "medians": {
            label: {
                key: median(t[key] for t in trials if t["checkpoint"] == label)
                for key in fields
            }
            for label in ("initial", "final")
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("initial", "final", "data", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 2:
        parser.error("at least two repeats are required")
    result = compare(args.initial, args.final, args.data, args.repeats)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")

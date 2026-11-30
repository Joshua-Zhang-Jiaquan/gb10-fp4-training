"""Check bit-exact control/embedding expansion and time it in full-model decode."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median

import numpy as np
import torch

import inkling_weights as iw
from inkling_eval import generation_trial
from inkling_model import PackedValue, load_packed
from weights import decode


@torch.inference_mode()
def check_and_measure(args):
    model, _ = load_packed(args.model)
    iw.USE_FUSED_UNPACK = True
    checked = 0
    for leaf in model.modules():
        if isinstance(leaf, PackedValue):
            q, s, g = leaf.codes, leaf.scales, leaf.global_scale
            expected = decode(q, s, g).to(leaf.dtype)
            torch.testing.assert_close(
                iw.unpack_value(q, s, g, leaf.dtype), expected, atol=0, rtol=0
            )
            checked += leaf.numel
    # Cover every nibble, every positive finite block scale and several outer scales.
    pairs = torch.arange(256, device="cuda", dtype=torch.uint8).repeat(127, 1)
    q = pairs[None].expand(3, -1, -1).contiguous()
    s = (
        torch.arange(127, device="cuda", dtype=torch.uint8)[None, :, None]
        .expand(3, -1, 32)
        .contiguous()
    )
    g = torch.tensor([0.00015, 0.31, 12.5], device="cuda", dtype=torch.float32)
    for dtype in (torch.float32, torch.bfloat16):
        torch.testing.assert_close(
            iw.unpack_value(q, s, g, dtype), decode(q, s, g).to(dtype), atol=0, rtol=0
        )
    row = np.load(args.data / "dev.npy")[0, :-1]
    ids = torch.tensor(row, device="cuda", dtype=torch.long)[None]
    expected = np.load(args.expected_logits)
    trials = []
    for enabled in (False, True):
        iw.USE_FUSED_UNPACK = enabled
        logits = model(ids, use_cache=False).logits[0, [0, -1]].float().cpu().numpy()
        if not np.array_equal(logits, expected):
            raise ValueError(f"fused={enabled} changed sentinel logits")
        generation_trial(model, ids, 2)
    for i in range(3):
        for enabled in (False, True) if i % 2 == 0 else (True, False):
            iw.USE_FUSED_UNPACK = enabled
            r = dict(
                generation_trial(model, ids, args.decode_tokens),
                fused_unpack=enabled,
                repeat=i + 1,
            )
            trials.append(r)
            print(json.dumps(r), flush=True)
    med = {
        key: {
            flag: median(r[key] for r in trials if r["fused_unpack"] == flag)
            for flag in (False, True)
        }
        for key in ("ttft_s", "decode_tokens_s", "end_to_end_s")
    }
    report = {
        "control_values_checked": checked,
        "sentinel_logits_compared": int(expected.size),
        "sentinel_logit_sha256": hashlib.sha256(expected.tobytes()).hexdigest(),
        "all_exact": True,
        "decode_tokens_per_sequence": args.decode_tokens,
        "trials": trials,
        "medians": med,
        "decode_speedup": med["decode_tokens_s"][True] / med["decode_tokens_s"][False],
    }
    args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "data", "expected-logits", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--decode-tokens", type=int, default=16)
    args = p.parse_args()
    if args.decode_tokens < 2:
        p.error("at least two output tokens required")
    check_and_measure(args)

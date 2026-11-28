"""Compare full-group and active-expert decode kernels on release layer zero."""

import argparse
import json
import statistics
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import AutoConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopExperts

from inkling_model import InklingExperts
from inkling_weights import InklingProjection, RowMaster
from native import trace_launches


@torch.inference_mode()
def run(model_path, shard):
    config = AutoConfig.from_pretrained(model_path).text_config
    with torch.device("meta"):
        shape = Inkling2LoopExperts(config)
    projs = []
    with safe_open(str(shard), framework="pt", device="cpu") as src:
        for key in ("w13_weight", "w2_weight"):
            master = RowMaster.from_release(
                src, "model.llm.layers.0.mlp.experts." + key
            )
            projs.append(InklingProjection(master, master.codes.shape[1]))
    experts = InklingExperts(shape, *projs).eval()
    torch.manual_seed(732)
    rows = []
    for batch in (1, 2, 4):
        x = torch.randn(batch, config.hidden_size, dtype=torch.bfloat16, device="cuda")
        scores, ids = torch.randn(batch, 128, device="cuda").topk(8, dim=-1)
        weights = scores.softmax(-1)
        outputs = []
        for indexed in (False, True):
            experts.indexed_decode = indexed
            for _ in range(5):
                experts(x, ids, weights)
            torch.cuda.synchronize()
            times = []
            for _ in range(20):
                begin, end = (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
                begin.record()
                experts(x, ids, weights)
                end.record()
                end.synchronize()
                times.append(begin.elapsed_time(end))
            with trace_launches() as trace:
                outputs.append(experts(x, ids, weights))
            torch.cuda.synchronize()
            rows.append(
                {
                    "batch": batch,
                    "indexed": indexed,
                    "warmup": 5,
                    "trials_ms": times,
                    "median_ms": statistics.median(times),
                    "kernel_trace": [
                        dict(**info, ms=a.elapsed_time(b)) for a, b, info in trace
                    ],
                }
            )
        err = (outputs[0] - outputs[1]).float().norm() / outputs[
            0
        ].float().norm().clamp_min(1e-30)
        if err > 0.02 or not torch.isfinite(err):
            raise AssertionError(f"indexed route parity error: {err.item()}")
        rows[-1]["relative_l2"] = err.item()
    return {
        "fixture": "released layer 0 weights, seeded synthetic hidden states and top-8 routes",
        "runs": rows,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "shard", "out"):
        p.add_argument("--" + key, required=True, type=Path)
    args = p.parse_args()
    result = run(args.model, args.shard)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print([(r["batch"], r["indexed"], r["median_ms"]) for r in result["runs"]])

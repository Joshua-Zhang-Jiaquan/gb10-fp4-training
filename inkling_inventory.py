"""Reconcile release tensor headers, the shard index and ModelOpt declarations."""

import argparse
import json
import math
import struct
from collections import defaultdict
from pathlib import Path


def header(path):
    with path.open("rb") as f:
        (size,) = struct.unpack("<Q", f.read(8))
        if size > 32 * 1024**2:
            raise ValueError("invalid safetensors header length")
        tensors = json.loads(f.read(size))
    tensors.pop("__metadata__", None)
    offset = 0
    for t in sorted(tensors.values(), key=lambda item: item["data_offsets"]):
        start, stop = t["data_offsets"]
        if start != offset or stop < start:
            raise ValueError("noncontiguous safetensors data ranges")
        offset = stop
    return tensors, 8 + size + offset


def inventory(model_dir, main_file, auxiliary):
    quant = json.loads((model_dir / "hf_quant_config.json").read_text())
    index = json.loads((model_dir / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    main, main_size = header(main_file)
    if main.keys() != index.keys():
        raise ValueError("shard index differs from tensor header")
    mtp, mtp_size = header(auxiliary)
    summary = defaultdict(
        lambda: {"tensors": 0, "learned_values": 0, "payload_bytes": 0}
    )
    records = []
    for component, contents in (("model", main), ("mtp", mtp)):
        decl = {}
        for group in quant[component]["parameter_groups"]:
            for name in group["tensors"]:
                if name in decl:
                    raise ValueError(f"duplicate declaration for {name}")
                decl[name] = group
        if missing := decl.keys() - contents.keys():
            raise ValueError(f"declared tensors missing from {component}: {missing}")
        for name, t in contents.items():
            kind = (
                "auxiliary"
                if component == "mtp"
                else (
                    "text"
                    if name.startswith("model.llm.")
                    else "vision"
                    if name.startswith("model.visual.")
                    else None
                )
            )
            if kind is None:
                raise ValueError(f"unknown model prefix: {name}")
            shape = list(t["shape"])
            if name in decl:
                precision = decl[name]["compute_dtype"]
                if precision == "nvfp4":
                    if t["dtype"] != "U8":
                        raise ValueError(f"unexpected NVFP4 storage: {name}")
                    shape[-1] *= 2
                learned = math.prod(shape)
            else:
                parents = [
                    name.removesuffix(suffix)
                    for suffix in ("_scale", "_amax", "_outer_scale_denominator")
                    if name.endswith(suffix)
                ]
                if not any(
                    p in decl and decl[p]["compute_dtype"] in ("nvfp4", "mxfp8")
                    for p in parents
                ):
                    raise ValueError(f"unexplained tensor: {name}")
                precision, learned = "scale_metadata", 0
            nbytes = t["data_offsets"][1] - t["data_offsets"][0]
            data = summary[f"{kind}/{precision}"]
            data["tensors"] += 1
            data["learned_values"] += learned
            data["payload_bytes"] += nbytes
            records.append(
                {
                    "name": name,
                    "component": kind,
                    "source_dtype": t["dtype"],
                    "format": precision,
                    "logical_shape": shape,
                    "learned_values": learned,
                    "payload_bytes": nbytes,
                }
            )
    return {
        "main_file_bytes": main_size,
        "auxiliary_file_bytes": mtp_size,
        "summary": dict(summary),
        "tensors": records,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--main-header", type=Path)
    p.add_argument("--mtp-header", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    main = args.main_header or next(args.model.glob("model-*.safetensors"))
    report = inventory(
        args.model, main, args.mtp_header or args.model / "mtp.safetensors"
    )
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["summary"], indent=2))

"""Prepare a disjoint confirmation split or evaluate the paired noninferiority gate."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def prepare(source, existing, model, out, count):
    from tokenizers import Tokenizer

    from inkling_data import articles, sha_file

    manifest = json.loads((existing / "manifest.json").read_text())
    tokenizer_path = model / "tokenizer.json"
    if sha_file(tokenizer_path) != manifest["tokenizer_sha256"]:
        raise ValueError("confirmation tokenizer differs")
    seen = set().union(
        *(manifest[key]["document_ids"] for key in ("train", "dev", "test"))
    )
    paths = sorted(source.glob("train-*.parquet"))
    if not paths or any(
        sha_file(p) != manifest["source_sha256"].get(p.name) for p in paths
    ):
        raise ValueError("raw training corpus differs")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    documents = []
    rows = []
    length = manifest["sequence_length"]
    for article in articles(paths):
        key = hashlib.sha256(article.encode()).hexdigest()
        if key in seen:
            continue
        seen.add(key)
        ids = tokenizer.encode(article, add_special_tokens=False).ids
        if len(ids) > length:
            documents.append(key)
            rows.append(ids[: length + 1])
            if len(rows) == count:
                break
    if len(rows) != count:
        raise ValueError("insufficient disjoint documents")
    out.mkdir(parents=True, exist_ok=False)
    np.save(out / "confirmation.npy", np.asarray(rows, dtype=np.int32))
    meta = {
        "confirmation": {
            "document_ids": documents,
            "predicted_tokens": len(rows) * length,
        },
        "array_sha256": sha_file(out / "confirmation.npy"),
        "tokenizer_sha256": manifest["tokenizer_sha256"],
        "excluded_manifest_sha256": sha_file(existing / "manifest.json"),
    }
    (out / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")


def paired(reference, candidate):
    a, b = [x["documents"] for x in (reference, candidate)]
    if len(a) < 2 or len(a) != len(b) or len({x["doc"] for x in a}) != len(a):
        raise ValueError("need unique paired confirmation documents")
    for u, v in zip(a, b, strict=True):
        if (u["doc"], u["n"]) != (v["doc"], v["n"]) or u["n"] <= 0:
            raise ValueError("unmatched documents")
    delta = np.array([v["nll_sum"] - u["nll_sum"] for u, v in zip(a, b, strict=True)])
    sizes = np.array([v["n"] for v in a])
    ids = np.random.default_rng(20261130).integers(len(a), size=(10000, len(a)))
    boot = delta[ids].sum(1) / sizes[ids].sum(1)
    upper = float(np.quantile(boot, 0.95))
    return {
        "documents": len(a),
        "predicted_tokens": int(sizes.sum()),
        "control_nats": reference["nats_per_target"],
        "candidate_nats": candidate["nats_per_target"],
        "control_prompt_accuracy": reference["prompt_accuracy"],
        "candidate_prompt_accuracy": candidate["prompt_accuracy"],
        "prompts": len(reference["prompts"]),
        "bootstrap_resamples": len(boot),
        "bootstrap_seed": 20261130,
        "paired_documents": [
            {
                "sha256": str(u["doc"]),
                "targets": int(u["n"]),
                "control_nll_sum": u["nll_sum"],
                "candidate_nll_sum": v["nll_sum"],
            }
            for u, v in zip(a, b, strict=True)
        ],
        "delta_nats_per_token": float(delta.sum() / sizes.sum()),
        "one_sided_95_upper": upper,
        "pass": upper <= 0,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    p = sub.add_parser("prepare")
    for k in ("source", "existing", "model", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--count", type=int, default=64)
    p = sub.add_parser("compare")
    for k in ("reference", "candidate", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.source, args.existing, args.model, args.out, args.count)
    else:
        r = paired(
            *[json.loads(p.read_text()) for p in (args.reference, args.candidate)]
        )
        args.out.write_text(json.dumps(r, indent=2, allow_nan=False) + "\n")

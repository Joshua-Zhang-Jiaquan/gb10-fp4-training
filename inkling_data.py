"""Build repeatable, document-disjoint WikiText inputs with Inkling's tokenizer."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer


def articles(paths):
    lines = []
    for path in paths:
        for batch in pq.ParquetFile(path).iter_batches(
            batch_size=512, columns=["text"]
        ):
            for raw in batch.column(0).to_pylist():
                line = raw.strip()
                if not line:
                    continue
                if (
                    line.startswith("= ")
                    and not line.startswith("= =")
                    and line.endswith(" =")
                    and lines
                ):
                    yield "\n".join(lines)
                    lines = []
                lines.append(line)
    if lines:
        yield "\n".join(lines)


def sha_file(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def prepare(model, data, out, seq_len=512, train_positions=3 * 128 * 2048):
    if train_positions % seq_len:
        raise ValueError("train_positions must be divisible by seq_len")
    out.mkdir(parents=True, exist_ok=True)
    tokenizer_file = model / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tokenizer_file))
    train_files = sorted(data.glob("train-*.parquet"))
    val_files = sorted(data.glob("validation-*.parquet"))
    if not train_files or not val_files:
        raise ValueError("expected WikiText train and validation parquet files")
    eval_docs = []
    seen = set()
    for doc in articles(val_files):
        digest = hashlib.sha256(doc.encode()).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        ids = tokenizer.encode(doc, add_special_tokens=False).ids
        if len(ids) > seq_len:
            eval_docs.append((digest, ids[: seq_len + 1]))
    eval_docs.sort()
    if len(eval_docs) < 4:
        raise ValueError("too few distinct held-out articles")
    # Alternating sorted hashes balances document counts independently of file order.
    manifest = {
        "sequence_length": seq_len,
        "tokenizer_sha256": sha_file(tokenizer_file),
        "source_sha256": {p.name: sha_file(p) for p in train_files + val_files},
    }
    for idx, split in enumerate(("dev", "test")):
        rows = eval_docs[idx::2]
        np.save(out / f"{split}.npy", np.asarray([x[1] for x in rows], dtype=np.int32))
        manifest[split] = {
            "document_ids": [x[0] for x in rows],
            "predicted_tokens": len(rows) * seq_len,
        }
    examples, doc_ids = [], []
    for doc in articles(train_files):
        digest = hashlib.sha256(doc.encode()).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        ids = tokenizer.encode(doc, add_special_tokens=False).ids
        prior_count = len(examples)
        for start in range(0, len(ids) - seq_len, seq_len):
            examples.append(ids[start : start + seq_len + 1])
            if len(examples) * seq_len == train_positions:
                break
        if len(examples) > prior_count:
            doc_ids.append(digest)
        if len(examples) * seq_len == train_positions:
            break
    if len(examples) * seq_len != train_positions:
        raise ValueError("insufficient training positions")
    np.save(out / "train.npy", np.asarray(examples, dtype=np.int32))
    manifest["train"] = {"document_ids": doc_ids, "predicted_tokens": train_positions}
    manifest["array_sha256"] = {
        k: sha_file(out / f"{k}.npy") for k in ("train", "dev", "test")
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "data", "out"):
        parser.add_argument(f"--{key}", required=True, type=Path)
    args = parser.parse_args()
    manifest = prepare(args.model, args.data, args.out)
    print(
        json.dumps(
            {k: manifest[k]["predicted_tokens"] for k in ("train", "dev", "test")}
        )
    )

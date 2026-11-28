"""Verify an adapter-free checkpoint against its stored validation loss."""

import argparse
import hashlib
import json
import math
import shutil
import tempfile
from pathlib import Path

import torch

from load_packed import load_packed
from train import dataset, evaluate


def verify(model_dir, checkpoint, data_dir):
    # Isolate from all pretrained weights and force local-only model loading.
    with tempfile.TemporaryDirectory() as tmp:
        config_dir = Path(tmp)
        for name in (
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
        ):
            shutil.copyfile(model_dir / name, config_dir / name)
        train_tokens, val_tokens = dataset(config_dir, data_dir)
        model = load_packed(config_dir, checkpoint)

    state = torch.load(checkpoint, weights_only=True, mmap=True, map_location="cpu")
    by_role = {}
    for key, tensor in state["master"].items():
        suffix = key.rsplit(".", 1)[-1]
        if suffix in ("codes", "q"):
            role = "packed_weights"
            expected = torch.uint8
        elif suffix in ("tiles", "s"):
            role = "block_scales"
            expected = torch.uint8
        elif suffix in ("global_scale", "g"):
            role = "global_scales"
            expected = torch.float32
        elif key.endswith(".original") and tensor.numel() == 0:
            continue
        else:
            raise ValueError(f"Unexpected master entry: {key}")
        if tensor.dtype != expected:
            raise ValueError(f"{key}: {tensor.dtype}")
        by_role[role] = by_role.get(role, 0) + tensor.numel() * tensor.element_size()
    assert 2 * by_role["packed_weights"] == 3_298_788_864
    assert model.model.embed_tokens.master is model.lm_head.master
    assert all(p.numel() == 0 for p in model.parameters())
    measured, _ = evaluate(model, val_tokens)
    error = abs(measured - state["loss"])
    assert math.isfinite(error) and error <= 1e-5, (measured, state["loss"])
    with checkpoint.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    return dict(
        round=state["round"],
        stored_loss=state["loss"],
        reloaded_loss=measured,
        abs_error=error,
        checkpoint_sha256=digest,
        checkpoint_bytes=checkpoint.stat().st_size,
        logical_weight_count=2 * by_role["packed_weights"],
        payload_bytes=by_role,
        tied_embedding_head=True,
        adapter_parameters=0,
        pretrained_shards_available=False,
        train_tokens_sha256=hashlib.sha256(train_tokens.numpy().tobytes()).hexdigest(),
        validation_tokens_sha256=hashlib.sha256(
            val_tokens.numpy().tobytes()
        ).hexdigest(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("model", "checkpoint", "data"):
        parser.add_argument("--" + key, required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.model, args.checkpoint, args.data), indent=2))

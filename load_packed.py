"""Load an adapter-free Granite NVFP4 model from the local packed checkpoint."""

import argparse
from pathlib import Path

import torch
from granite import Projection, load_granite
from transformers import AutoTokenizer


def load_packed(config_dir, checkpoint_path):
    state = torch.load(
        checkpoint_path, weights_only=True, mmap=True, map_location="cpu"
    )
    if state["bf16"]:
        raise ValueError("expected an NVFP4 checkpoint")
    model = load_granite(config_dir, packed=True, empty=True)
    for projection in model.modules():
        if isinstance(projection, Projection) and hasattr(projection, "a"):
            del projection.a, projection.b
    model.load_state_dict(state["master"], strict=True)
    return model.eval()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("prompt")
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.config, local_files_only=True)
    model = load_packed(args.config, args.checkpoint)
    with torch.inference_mode():
        ids = tokenizer(args.prompt, return_tensors="pt").input_ids.cuda()
        logits = model(input_ids=ids, use_cache=False).logits
        print(tokenizer.decode(logits[0, -1].argmax().view(1)))

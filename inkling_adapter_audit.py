"""Record sampled layer outputs and quantization of actual AdamW updates."""

import json
import re
from contextlib import contextmanager

import torch

from inkling_weights import InklingProjection


def physical(name):
    match = re.search(r"(?:^|\.)layers\.(0|11|23)\.", name)
    return int(match[1]) if match else None


@contextmanager
def observe(model, optimizer, step, directory):
    from inkling_model import InklingExperts

    handles = []
    counts = {}
    outputs = {}
    records = []
    for name, module in model.named_modules():
        layer = physical(name)
        if layer is None:
            continue
        if isinstance(module, InklingExperts):

            def route(_, args, layer=layer):
                ids = args[1].detach().reshape(-1)
                c = torch.bincount(ids, minlength=128)
                counts[layer] = c if layer not in counts else counts[layer] + c

            handles.append(module.register_forward_pre_hook(route))
        if isinstance(module, InklingExperts) or (
            isinstance(module, InklingProjection)
            and module.rank
            and module.master.codes.size(0) == 1
        ):

            def output(_, args, y, name=name):
                flat = y.detach().reshape(-1)
                outputs.setdefault(name, []).append(
                    flat[:: max(1, flat.numel() // 256)][:256].float().cpu()
                )

            handles.append(module.register_forward_hook(output))

    def sample(name, factor, updated, iteration):
        layer = physical(name)
        if layer is None:
            return
        expert = factor.codes.size(0) > 1
        groups = {"dense": 0}
        if expert:
            histogram = counts.get(layer)
            if histogram is None:
                return
            groups = {
                "frequent": int(histogram.argmax()),
                "rare": int(histogram.argmin()),
            }
        # Replay rounding on the SAME update under two policies before modifying the live master.
        original = factor.decode()
        import copy

        for policy in ("refit", "preserve"):
            trial = copy.deepcopy(factor)
            trial.encode(updated, iteration, policy == "preserve")
            for label, i in groups.items():
                prior = factor.codes[i]
                now = trial.codes[i]
                diff = prior ^ now
                decoded = trial.decode()[i].float()
                target = updated[i].float()
                error = (decoded - target).square().sum().item()
                update = (target - original[i].float()).square().sum().item()
                records.append(
                    {
                        "name": name,
                        "route": label,
                        "expert": i,
                        "assignments": int(counts[layer][i]) if expert else None,
                        "policy": policy,
                        "elements": target.numel(),
                        "update_squared_norm": update,
                        "rounding_squared_error": error,
                        "unchanged_codes": int(
                            ((diff & 15) == 0).sum() + ((diff >> 4) == 0).sum()
                        ),
                        "saturated_codes": int(
                            ((now & 7) == 7).sum() + (((now >> 4) & 7) == 7).sum()
                        ),
                    }
                )

    if hasattr(optimizer, "packed"):
        optimizer.audit = sample
    try:
        yield
    finally:
        if hasattr(optimizer, "packed"):
            optimizer.audit = None
        for handle in handles:
            handle.remove()
    directory.mkdir(exist_ok=True)
    torch.save(outputs, directory / f"layer-outputs-{step}.pt")
    (directory / f"rounding-{step}.json").write_text(
        json.dumps(records, allow_nan=False) + "\n"
    )

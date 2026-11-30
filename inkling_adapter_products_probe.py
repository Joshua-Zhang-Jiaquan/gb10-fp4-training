"""Compare packed adapter products on real routed rows. Keep raw operands local."""

import argparse
import json
from functools import partial
from pathlib import Path
from statistics import median
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

import inkling_pointer as pointer
import inkling_tile_epilogue as epilogue
from inkling_batched_pointer_probe import measure_methods
from inkling_eval import load_live_adapters
from inkling_expert_graph import collect_routes
from inkling_model import load_packed
from inkling_packed_adapter import PackedAdapters
from inkling_packed_projection import contract
from inkling_weights import scale_product, token_operands
from native import gemm
from weights import activation


def native_weight(p, transpose):
    q, s, g = p.values()
    if transpose:
        w = p.decode().mT.contiguous()
        w = F.pad(w, (0, (-w.size(2)) % 64))
        return activation(w)
    k = q.size(2) * 2
    pad = (-k) % 64
    return F.pad(q, (0, pad // 2)), F.pad(s, (0, pad // 16)), g


def native_product(rows, owners, weight):
    x = F.pad(rows, (0, (-rows.size(-1)) % 64))
    data, gains = token_operands(x)
    args = tuple(w.index_select(0, owners.long()).contiguous() for w in weight)
    return scale_product(gemm(data, args), gains)


def run(args):
    torch.manual_seed(2184)
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory = False
    model, _ = load_packed(args.model)
    load_live_adapters(model, args.model, args.adapters)
    pack = PackedAdapters(model, 20261128, 1)
    ids = torch.tensor(
        np.load(args.data / "train.npy", mmap_mode="r")[:4, :-1],
        device="cuda",
        dtype=torch.long,
    )
    report = {}
    for index in (0, 11, 23):
        report[str(index)] = measure_layer(model, pack, ids, index)
    return report


def measure_layer(model, pack, ids, index):
    expert = model.model.layers[index].mlp.experts
    with pack.materialize(False):
        ((x, route, gates),) = collect_routes(model, expert, [ids])
    counts = route.flatten().bincount(minlength=expert.count)
    stats = []
    result = {"expert_counts": counts.tolist(), "phases": stats}

    def record(name, methods, reference=None, **metadata):
        with torch.no_grad():
            clocks = measure_methods(methods)
            rows = {}
            for label, fn in methods.items():
                y = fn()
                r = {
                    "median_ms": median(clocks[label]),
                    "samples_ms": clocks[label],
                }
                if reference is not None:
                    d = y.float() - reference.float()
                    r.update(
                        max_abs=d.abs().max().item(),
                        relative_l2=(
                            d.norm() / reference.float().norm().clamp_min(1e-20)
                        ).item(),
                    )
                rows[label] = r
            stats.append(dict(phase=name, methods=rows, **metadata))

    with pack.materialize(True):
        maps = {
            getattr(m, k).data_ptr(): (getattr(m, "packed_" + k), name, k)
            for name, m in (("up", expert.up), ("down", expert.down))
            for k in ("a", "b")
        }
        original_contract = pointer.contract_rows
        original_expand = epilogue.expand_active
        original_grad = pointer.ordered_gradient

        def contraction(x, weight, owners, source, tile, **kw):
            factor, proj, k = maps[weight.data_ptr()]
            transposed = k == "b"
            base = partial(original_contract, x, weight, owners, source, tile, **kw)
            y = base()
            prepared = native_weight(factor, transposed)

            def native(w):
                src = source.view(-1, tile).long()
                rows = x[src.clamp_min(0)].masked_fill((src < 0)[..., None], 0.0)
                return native_product(rows, owners, w)

            record(
                proj
                + ("-backward-contraction" if transposed else "-forward-contraction"),
                {
                    "decoded": base,
                    "fused_decode": partial(
                        contract, x, factor, owners, source, tile, transposed
                    ),
                    "native_prepared": lambda: native(prepared),
                    "native_with_weight_prep": lambda: native(
                        native_weight(factor, transposed)
                    ),
                },
                y,
                active_rows=x.size(0),
                padded_rows=source.numel(),
                width=x.size(1),
                rank=16,
                packed_weight_bytes=sum(
                    t.numel() * t.element_size() for t in factor.values()
                ),
            )
            return y

        def expansion(middle, weight, owners, source, n, base=None, factor=1.0, **kw):
            p, proj, k = maps[weight.data_ptr()]
            transposed = k == "a"

            def serial(packed):
                opts = dict(kw, reuse_base=False, packed=packed)
                return original_expand(
                    middle, weight, owners, source, n, base, factor, **opts
                )

            y = serial(None)
            # Convert a tile map into compact slots once, as in the trainer.
            dst = source.flatten()
            slots = torch.empty(n, device=source.device, dtype=torch.long)
            good = dst >= 0
            slots[dst[good].long()] = torch.arange(dst.numel(), device=dst.device)[good]
            prepared = native_weight(p, transposed)

            def native(w):
                v = (
                    native_product(middle, owners, w)
                    .flatten(0, 1)
                    .index_select(0, slots)
                )
                return v if base is None else base + v * factor

            record(
                proj + ("-input-gradient" if transposed else "-forward-expansion"),
                {
                    "decoded": lambda: serial(None),
                    "fused_decode": lambda: serial(p),
                    "native_prepared": lambda: native(prepared),
                    "native_with_weight_prep": lambda: native(
                        native_weight(p, transposed)
                    ),
                },
                y,
                active_rows=n,
                padded_rows=source.numel(),
                native_k=64,
                logical_k=16,
                native_padded_input_bytes=source.numel() * 64 * 2,
            )
            return y

        def gradient(*a, **kw):
            fn = partial(original_grad, *a, **kw)
            record("adapter-weight-gradient", {"ordered": fn})
            return fn()

        with (
            patch.object(pointer, "contract_rows", contraction),
            patch.object(epilogue, "expand_active", expansion),
            patch.object(pointer, "ordered_gradient", gradient),
        ):
            x.requires_grad_()
            y = expert(x, route, gates)
            torch.autograd.grad(y, x, torch.randn_like(y))
        for leaf in ("a", "b"):
            p = getattr(expert.up, "packed_" + leaf)
            val = p.decode()
            record(
                "repack-" + leaf,
                {"repack": partial(p.encode, val, pack.iteration, False)},
            )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "adapters", "data", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(json.dumps(run(args), allow_nan=False, indent=2) + "\n")

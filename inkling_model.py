"""Text-only Inkling conversion, including the official loop and attention code."""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors import safe_open
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import parametrize
from transformers import Inkling2LoopForCausalLM, Inkling2LoopTextConfig

from inkling_weights import InklingProjection, RowMaster, unpack_value
from weights import activation, decode

TILE_EPILOGUES = frozenset(
    (
        "epilogue",
        "epilogue-trim",
        "direct",
        "tile-sum",
        "serial",
        "pointer",
        "pointer-grad",
        "pointer-meta",
        "pointer-layout",
        "stream-grad",
        "ordered-grad",
        "device",
    )
)


class PackedValue(nn.Module):
    """Packed leaf for small parameters accessed directly in official model code."""

    def __init__(self, tensor, dtype):
        super().__init__()
        self.shape = tuple(tensor.shape)
        self.numel = tensor.numel()
        self.dtype = dtype
        cols = (self.numel + 15) // 16 * 16
        if tensor.is_meta:
            q = tensor.new_empty(1, 1, cols // 2, dtype=torch.uint8)
            s = tensor.new_empty(1, 1, cols // 16, dtype=torch.uint8)
            g = tensor.new_empty(1, dtype=torch.float32)
        else:
            x = F.pad(tensor.detach().reshape(-1), (0, cols - self.numel)).view(
                1, 1, cols
            )
            q, s, g = activation(x)
        for name, buf in zip(("codes", "scales", "global_scale"), (q, s, g)):
            self.register_buffer(name, buf)

    def right_inverse(self, x):
        return x.new_empty(0)

    def forward(self, _):
        return (
            unpack_value(self.codes, self.scales, self.global_scale, self.dtype)
            .flatten()[: self.numel]
            .reshape(self.shape)
        )


class PackedEmbedding(nn.Module):
    def __init__(self, old):
        super().__init__()
        self.master = RowMaster.from_float(old.weight)
        self.embed_norm = old.embed_norm

    def forward(self, ids):
        q = self.master.codes[0, ids.flatten()][None]
        s = self.master.scales[0, ids.flatten()][None]
        x = unpack_value(q, s, self.master.global_scale, torch.bfloat16).view(
            *ids.shape, -1
        )
        return self.embed_norm(x)


class InklingExperts(nn.Module):
    def __init__(self, old, up, down):
        super().__init__()
        self.up, self.down = up, down
        self.act_fn = old.act_fn
        self.count = old.num_experts
        self.indexed_decode = True
        combine_mode = os.environ.get("INKLING_FUSED_COMBINE", "0")
        if combine_mode not in ("0", "1", "ordered", "ordered-dx"):
            raise ValueError(
                "INKLING_FUSED_COMBINE must be 0, 1, ordered or ordered-dx"
            )
        self.fused_combine = {"0": False, "1": True}.get(combine_mode, combine_mode)
        self.gather_input = os.getenv("INKLING_GATHER_INPUT", "0") == "1"
        self.pack_routed_input = os.getenv("INKLING_PACK_ROUTED_INPUT", "0") == "1"
        self.grouped_products = os.environ.get("INKLING_GROUPED_EXPERTS", "0") == "1"
        activation_mode = os.environ.get("INKLING_FUSED_SWIGLU", "0")
        if activation_mode not in (
            "0",
            "1",
            "lookup",
            "lookup-scalar",
            "lookup-replay",
        ):
            raise ValueError(
                "INKLING_FUSED_SWIGLU must be 0, 1, lookup, lookup-scalar or lookup-replay"
            )
        self.fused_swiglu = {"0": False, "1": True}.get(
            activation_mode, activation_mode
        )
        self.segmented_adapter = os.environ.get("INKLING_SEGMENTED_ADAPTER", "0") == "1"
        tile_mode = os.environ.get("INKLING_TILED_ADAPTER", "0")
        if tile_mode not in ("0", "1", "fp32", "compact", *TILE_EPILOGUES):
            raise ValueError(f"unknown INKLING_TILED_ADAPTER setting {tile_mode!r}")
        self.tiled_adapter = {"0": None, "1": "bf16"}.get(tile_mode, tile_mode)
        if self.tiled_adapter and self.segmented_adapter:
            raise ValueError("select one grouped LoRA backend")
        self.compact_activation = (
            os.environ.get("INKLING_COMPACT_EXPERT_ACTIVATION", "0") == "1"
        )

    def forward(self, x, indices, weights):
        if (
            self.indexed_decode
            and not torch.is_grad_enabled()
            and x.size(0) <= 4
            and not self.up.reference
            and self.up.bf16_control is None
        ):
            ids = indices.flatten().contiguous()
            tokens = x[:, None].expand(-1, indices.size(1), -1).reshape(len(ids), -1)
            gate, up = self.up.selected(tokens, ids).chunk(2, -1)
            result = self.down.selected(self.act_fn(gate, up), ids).view(
                *indices.shape, -1
            )
            return (result.float() * weights.float().unsqueeze(-1)).sum(1).to(x.dtype)
        if (
            self.grouped_products
            and not self.up.reference
            and self.up.bf16_control is None
        ):
            from inkling_grouped import routed

            return routed(self, x, indices, weights)
        groups, order = indices.flatten().sort(stable=True)
        counts = torch.bincount(groups, minlength=self.count)
        capacity = int(counts.max())
        start = counts.cumsum(0) - counts
        slots = (
            groups * capacity
            + torch.arange(order.numel(), device=x.device)
            - start[groups]
        )
        token = order // indices.size(1)
        routed = x.new_zeros(self.count * capacity, x.size(-1)).index_copy(
            0, slots, x[token]
        )
        projected = self.up(routed.view(self.count, capacity, -1))
        if self.compact_activation and self.count * capacity > 2 * order.numel():
            gate, up = projected.flatten(0, 1).index_select(0, slots).chunk(2, -1)
            active = self.act_fn(gate, up)
            padded = active.new_zeros(self.count * capacity, active.size(-1))
            activation = padded.index_copy_(0, slots, active).view(
                self.count, capacity, -1
            )
        else:
            gate, up = projected.chunk(2, -1)
            activation = self.act_fn(gate, up)
        result = self.down(activation).flatten(0, 1)
        restore = torch.empty_like(order)
        restore[order] = slots
        assignment = result[restore].reshape(*indices.shape, -1)
        return (assignment.float() * weights.float().unsqueeze(-1)).sum(1).to(x.dtype)


def extract_text(full):
    with torch.device("meta"):
        text = Inkling2LoopForCausalLM(full.config.text_config)
    text.model = full.model.language_model
    text.lm_head = full.lm_head
    text.logit_softcap = full.logit_softcap
    return text.eval()


def convert_experts(model, start, end, source=None):
    compared_values = 0
    for index in range(start, end):
        layer = model.model.layers[index]
        old = layer.mlp.experts
        projections = []
        for field, key in (("gate_up_proj", "w13_weight"), ("down_proj", "w2_weight")):
            weight = getattr(old, field)
            if index < 20 and source is not None:
                master = RowMaster.from_release(
                    source, f"model.llm.layers.{index}.mlp.experts.{key}"
                )
                # Independently check the complete imported matrix against the HF
                # decoder, keeping the temporary integer code indices bounded.
                q, s, g = master.operands()
                mismatches = weight.new_zeros((), dtype=torch.long)
                for expert in range(len(g)):
                    span = slice(expert, expert + 1)
                    value = decode(q[span], s[span], g[span]).to(weight.dtype)
                    mismatches += (value != weight[span]).count_nonzero()
                if mismatches.item():
                    raise ValueError(
                        f"{mismatches.item()} decoded weights differ in layer {index} {key}"
                    )
                compared_values += weight.numel()
            else:
                master = RowMaster.from_float(weight)
            projections.append(InklingProjection(master, weight.size(1)))
        layer.mlp.experts = InklingExperts(old, *projections)
    return compared_values


def convert_linears(model, source=None, family=None):
    # These layers have BF16 interfaces and use normal Linear.forward. Message
    # gates, short convolutions and routers use mixed-dtype functional calls.
    for name, mod in list(model.named_modules()):
        if not isinstance(mod, nn.Linear) or mod.bias is not None:
            continue
        if name != "lm_head" and ".self_attn." not in name:
            continue
        if family is not None and family != (
            "head" if name == "lm_head" else "attention"
        ):
            continue
        if mod.in_features % 64 or (mod.out_features % 64 and name != "lm_head"):
            continue
        parent, _, leaf = name.rpartition(".")
        if name == "lm_head" and model.config.vocab_size > mod.out_features:
            # HF drops the padded vocabulary tail. Preserve those physical rows
            # in the checkpoint and slice the logits back to the public vocabulary.
            if mod.weight.is_meta:
                master = RowMaster(1, model.config.vocab_size, mod.in_features, "meta")
            else:
                if source is None:
                    raise ValueError(
                        "source shard required for padded unembedding rows"
                    )
                release_head = source.get_tensor("model.llm.unembed.weight").to(
                    mod.weight.device
                )
                if not torch.equal(release_head[: mod.out_features], mod.weight):
                    raise ValueError("unembedding differs from official loader")
                master = RowMaster.from_float(release_head, pad_rows=True)
        else:
            master = RowMaster.from_float(mod.weight, pad_rows=True)
        replacement = InklingProjection(master, mod.out_features)
        setattr(model.get_submodule(parent), leaf, replacement)


def convert_rest(model, dtypes=None, family=None):
    if family in (None, "embedding") and not isinstance(
        model.model.embed_tokens, PackedEmbedding
    ):
        model.model.embed_tokens = PackedEmbedding(model.model.embed_tokens)
    # Save exact reference computation dtypes for recreation from a meta model.
    leaf_dtypes = {}
    for name, mod in list(model.named_modules()):
        if isinstance(mod, RowMaster) or "parametrizations" in name.split("."):
            continue
        if "embed_tokens" in name:
            group = "embedding"
        elif ".mlp.gate" in name:
            group = "router"
        elif (
            "message_" in name
            or "attention_input" in name
            or "mlp_input" in name
            or "final_input" in name
        ):
            group = "loop_controls"
        else:
            group = "all_text"
        if family is not None and family != group:
            continue
        values = list(mod.named_parameters(recurse=False)) + [
            (key, value)
            for key, value in mod.named_buffers(recurse=False)
            if key not in mod._non_persistent_buffers_set
        ]
        for leaf, v in values:
            if not v.is_floating_point():
                continue
            key = f"{name}.{leaf}"
            dtype = v.dtype if dtypes is None else getattr(torch, dtypes[key])
            parametrize.register_parametrization(
                mod, leaf, PackedValue(v, dtype), unsafe=True
            )
            leaf_dtypes[key] = str(dtype).removeprefix("torch.")
    return leaf_dtypes


def add_adapters(model, rank=16, alpha=32, reference=False):
    for name, mod in list(model.named_modules()):
        if not isinstance(mod, InklingProjection):
            continue
        mod.reference = reference
        if name == "lm_head":
            continue
        parent, _, leaf = name.rpartition(".")
        adapted = InklingProjection(mod.master, mod.rows, rank, alpha, reference)
        setattr(model.get_submodule(parent), leaf, adapted)


def checkpoint_groups(model):
    for i, layer in enumerate(model.model.layers):
        yield f"layer-{i:02d}", layer
    for name, mod in model.model.named_children():
        if name != "layers":
            yield "text-" + name, mod
    yield "lm_head", model.lm_head
    yield "logit_softcap", model.logit_softcap


def master_state(module):
    adapters = {
        f"{name}.{leaf}".lstrip(".")
        for name, mod in module.named_modules()
        if isinstance(mod, InklingProjection) and mod.rank
        for leaf in ("a", "b")
    }
    return {k: v for k, v in module.state_dict().items() if k not in adapters}


def coverage(model):
    learned, payload, scales, owners = 0, 0, 0, 0
    pointers = set()
    for mod in model.modules():
        if not isinstance(mod, (RowMaster, PackedValue)):
            continue
        if mod.codes.data_ptr() in pointers:
            raise RuntimeError("duplicate persistent FP4 master")
        pointers.add(mod.codes.data_ptr())
        owners += 1
        learned += mod.numel if isinstance(mod, PackedValue) else mod.codes.numel() * 2
        payload += mod.codes.numel()
        scales += mod.scales.numel() + 4 * mod.global_scale.numel()
    return {
        "physical_masters": owners,
        "represented_values": learned,
        "code_bytes": payload,
        "scale_bytes": scales,
    }


def save_packed(model, dtypes, tokenizer, dest):
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        raise FileExistsError(dest)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "checkpoint"
        stage.mkdir()
        model.config.save_pretrained(stage)
        tokenizer.save_pretrained(stage)
        owned = set()
        groups = {}
        pipeline = os.getenv("INKLING_PIPELINED_SAVE", "0") == "1"
        writer = ThreadPoolExecutor(max_workers=1) if pipeline else nullcontext()
        with writer as pool:
            pending = None
            for name, mod in checkpoint_groups(model):
                local = master_state(mod)
                groups[name] = sum(t.numel() * t.element_size() for t in local.values())
                # Copy this group while the worker writes its predecessor. Wait before
                # submitting again so at most two groups occupy host memory.
                state = {k: v.detach().cpu() for k, v in local.items()}
                shard = stage / f"{name}.pt"
                if pool is None:
                    torch.save(state, shard)
                else:
                    if pending is not None:
                        pending.result()
                    pending = pool.submit(torch.save, state, shard)
                del state
                prefix = next(n for n, x in model.named_modules() if x is mod)
                owned.update(f"{prefix}.{k}" for k in local)
            if pending is not None:
                pending.result()
        expected = set(master_state(model))
        if owned != expected:
            raise RuntimeError(f"checkpoint state mismatch: {sorted(expected ^ owned)}")
        (stage / "packed.json").write_text(
            json.dumps(
                {
                    "version": 1,
                    "dtypes": dtypes,
                    "groups": groups,
                    "coverage": coverage(model),
                },
                indent=2,
            )
        )
        os.replace(stage, dest)


def load_packed(path):
    path = Path(path)
    manifest = json.loads((path / "packed.json").read_text())
    if manifest["version"] != 1:
        raise ValueError("unknown Inkling packed checkpoint version")
    config = Inkling2LoopTextConfig.from_pretrained(path, local_files_only=True)
    with torch.device("meta"):
        model = Inkling2LoopForCausalLM(config).requires_grad_(False)
        convert_experts(model, 0, config.num_hidden_layers)
        convert_linears(model)
        convert_rest(model, manifest["dtypes"])
    mmap_load = os.getenv("INKLING_MMAP_LOAD", "0") == "1"
    groups = list(checkpoint_groups(model))
    prefetch = os.getenv("INKLING_PREFETCH_SHARD", "0") == "1"
    if prefetch and not hasattr(os, "posix_fadvise"):
        raise ValueError("shard read-ahead requires POSIX file advice")
    for i, (name, mod) in enumerate(groups):
        if prefetch and i + 1 < len(groups):
            # Queue the beginning of the next shard while loading the current one.
            # Bounded hints use the page cache and allocate no second Python tensor.
            with (path / f"{groups[i + 1][0]}.pt").open("rb") as upcoming:
                fd = upcoming.fileno()
                length = min(os.fstat(fd).st_size, 64 << 20)
                chunk = 2 << 20
                for offset in range(0, length, chunk):
                    os.posix_fadvise(
                        fd, offset, min(chunk, length - offset), os.POSIX_FADV_WILLNEED
                    )
        state = torch.load(
            path / f"{name}.pt", weights_only=True, map_location="cuda", mmap=mmap_load
        )
        mod.load_state_dict(state, strict=True, assign=True)
    missing = [
        n
        for n, v in list(model.named_buffers()) + list(model.named_parameters())
        if v.is_meta
    ]
    if missing:
        raise RuntimeError(f"uninitialized runtime state: {missing}")
    relative_mode = os.getenv("INKLING_RELATIVE_BIAS", "0")
    if relative_mode not in ("0", "1", "layout", "trim"):
        raise ValueError("INKLING_RELATIVE_BIAS must be 0, 1, layout or trim")
    model.fast_relative_bias = {"0": False, "1": True}.get(relative_mode, relative_mode)
    if model.fast_relative_bias:
        from inkling_relative import set_relative_bias

        set_relative_bias(model, model.fast_relative_bias)
    rms_mode = os.getenv("INKLING_FUSED_RMS", "0")
    if rms_mode not in ("0", "1", "ordered", "ordered-edges", "ordered-apply"):
        raise ValueError(
            "INKLING_FUSED_RMS must be 0, 1, ordered, ordered-edges or ordered-apply"
        )
    model.fused_rms = {"0": False, "1": True}.get(rms_mode, rms_mode)
    if model.fused_rms:
        from inkling_rms import set_fused_rms

        set_fused_rms(model, model.fused_rms)
    if os.getenv("INKLING_ROUTER_GATHER") == "1":
        from inkling_router_gather import enable_router_gather

        enable_router_gather(model)
    if os.getenv("INKLING_DYNAMIC_TAPS") == "1":
        from inkling_dynamic_conv import enable_dynamic_taps

        enable_dynamic_taps(model)
    if os.getenv("INKLING_NORM_CAST") == "1":
        from inkling_rms import enable_decoder_norm_cast

        enable_decoder_norm_cast(model)
    if os.getenv("INKLING_OUTPUT_GATE") == "1":
        from inkling_output_gate import enable_output_gate

        enable_output_gate(model)
    clip = os.getenv("INKLING_HEAD_CLIP", "0")
    if clip not in ("0", "1", "native"):
        raise ValueError("expected INKLING_HEAD_CLIP=0, 1 or native")
    model.fused_head_clip = {"0": False, "1": True}.get(clip, clip)
    if model.fused_head_clip:
        from inkling_head_clip import enable_head_clip

        enable_head_clip(model, model.fused_head_clip)
    sink_mode = os.getenv("INKLING_FUSED_SINK", "0")
    if sink_mode not in (
        "0",
        "1",
        "ordered",
        "ordered-kv",
        "compact-kv",
        "relative-kv",
        "efficient",
    ):
        raise ValueError(
            "INKLING_FUSED_SINK must be 0, 1, ordered, ordered-kv, compact-kv, relative-kv or efficient"
        )
    model.fused_sink = {"0": False, "1": True}.get(sink_mode, sink_mode)
    if model.fused_sink:
        from inkling_sink import set_sink_attention

        set_sink_attention(model, model.fused_sink)
    residual_mode = os.getenv("INKLING_JOINED_RESIDUAL", "0")
    if residual_mode not in ("0", "1", "remat", "mix", "block", "reuse", "direct"):
        raise ValueError(
            "INKLING_JOINED_RESIDUAL must be 0, 1, remat, mix, block, reuse or direct"
        )
    model.joined_residual = {"0": False, "1": True}.get(residual_mode, residual_mode)
    if model.joined_residual:
        from inkling_residual import set_joined_residual

        set_joined_residual(model, model.joined_residual)
    message_mode = os.getenv("INKLING_MESSAGE_MIX", "0")
    if message_mode not in (
        "0",
        "1",
        "derivative",
        "edges",
        "strided",
        "joined",
        "native-joined",
        "gate-edges",
        "branch-remat",
        "gate-remat",
        "whole-gate",
        "whole-remat",
        "paired-forward",
    ):
        raise ValueError(
            "expected INKLING_MESSAGE_MIX=0, 1, derivative, edges, strided, joined, native-joined, gate-edges, branch-remat, gate-remat, whole-gate, whole-remat or paired-forward"
        )
    model.message_mix = {"0": False, "1": True}.get(message_mode, message_mode)
    if model.message_mix:
        from inkling_message import set_message_mix

        set_message_mix(model, model.message_mix)
    return model.eval(), manifest["dtypes"]


def release_reader(model_dir):
    index = json.loads((Path(model_dir) / "model.safetensors.index.json").read_text())
    shards = set(index["weight_map"].values())
    if len(shards) != 1:
        raise ValueError("expected the pinned single-shard checkpoint")
    return safe_open(str(Path(model_dir) / shards.pop()), framework="pt", device="cpu")

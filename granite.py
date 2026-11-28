"""Granite adapters for packed weight masters and a matched BF16 control."""

import math

import torch
from torch import nn
from transformers import AutoConfig, AutoModelForCausalLM
from weights import BaseProduct, Master, decode


class Projection(nn.Module):
    def __init__(self, w, packed, adapt=True):
        super().__init__()
        self.single = w.ndim == 2
        w = w.detach().reshape(-1, *w.shape[-2:])
        e, n, k = w.shape
        self.master = Master(w) if packed else None
        if not packed:
            self.register_buffer("base", w)
        if adapt:
            self.a = nn.Parameter(w.new_empty(e, 16, k))
            self.b = nn.Parameter(w.new_empty(e, n, 16))
            self.reset()

    @torch.no_grad()
    def reset(self):
        self.a.uniform_(-1 / math.sqrt(self.a.size(-1)), 1 / math.sqrt(self.a.size(-1)))
        self.b.zero_()

    def forward(self, x):
        shape = x.shape
        if self.single:
            x = x.reshape(1, -1, shape[-1])
        y = (
            BaseProduct.apply(x, self.master)
            if self.master is not None
            else torch.bmm(x, self.base.transpose(1, 2))
        )
        if hasattr(self, "a"):
            y = y + 2 * torch.bmm(
                torch.bmm(x, self.a.transpose(1, 2)), self.b.transpose(1, 2)
            )
        return y.reshape(*shape[:-1], y.size(-1))

    @torch.no_grad()
    def merge(self):
        changes = None
        if self.master is not None:
            changes = self.master.merge(self.a, self.b, 2.0)
        else:
            for i in range(len(self.a)):
                self.base[i].copy_(
                    self.base[i].float() + 2 * (self.b[i].float() @ self.a[i].float())
                )
        self.reset()
        return changes


class Experts(nn.Module):
    def __init__(self, old, packed):
        super().__init__()
        self.up = Projection(old.gate_up_proj, packed)
        self.down = Projection(old.down_proj, packed)
        self.count = old.num_experts
        self.act = old.act_fn

    def forward(self, x, indices, weights):
        flat = indices.flatten()
        groups, order = torch.sort(flat, stable=True)
        counts = torch.bincount(flat, minlength=self.count)
        capacity = int(counts.max())
        starts = counts.cumsum(0) - counts
        slots = (
            groups * capacity
            + torch.arange(flat.numel(), device=x.device)
            - starts[groups]
        )
        token = order // indices.size(1)
        routed = x.new_zeros(self.count * capacity, x.size(-1)).index_copy(
            0, slots, x[token]
        )
        gate, up = self.up(routed.view(self.count, capacity, -1)).chunk(2, -1)
        # Each assignment owns one slot. Restore top-k order before reducing,
        # so concurrent BF16 additions cannot change the next layer's routing.
        assignment_slots = torch.empty_like(order)
        assignment_slots[order] = slots
        output = self.down(self.act(gate) * up).flatten(0, 1)[assignment_slots]
        return (output.reshape(*indices.shape, -1) * weights[..., None]).sum(dim=1)


class PackedEmbedding(nn.Module):
    def __init__(self, head):
        super().__init__()
        # The head owns the one canonical payload.
        object.__setattr__(self, "master", head.master)

    def forward(self, ids):
        q = self.master.codes[0][ids.flatten()]
        s = self.master.tiles[0][ids.flatten() // 16]
        return (
            decode(q[None], s[None], self.master.global_scale)
            .to(torch.bfloat16)
            .reshape(*ids.shape, -1)
        )


class SmallWeight(nn.Module):
    """Pack vectors and router weights row-wise. Materialize for the small operation."""

    def __init__(self, w):
        super().__init__()
        from weights import activation

        self.shape = w.shape
        rows = w.numel() // w.size(-1)
        if w.is_meta:
            q = w.new_empty(1, rows, w.size(-1) // 2, dtype=torch.uint8)
            s = w.new_empty(1, rows, w.size(-1) // 16, dtype=torch.uint8)
            g = w.new_empty(1, dtype=torch.float32)
        else:
            q, s, g = activation(w.reshape(1, rows, w.shape[-1]))
        for name, t in zip(("q", "s", "g"), (q, s, g)):
            self.register_buffer(name, t)

    def forward(self, _):
        return decode(self.q, self.s, self.g).reshape(self.shape).to(torch.bfloat16)


def load_granite(path, packed=True, empty=False):
    if empty:
        config = AutoConfig.from_pretrained(path, local_files_only=True)
        with torch.device("meta"):
            model = AutoModelForCausalLM.from_config(
                config, dtype=torch.bfloat16, attn_implementation="sdpa"
            )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            path,
            dtype=torch.bfloat16,
            local_files_only=True,
            attn_implementation="sdpa",
            device_map="cuda",
        )
    model.requires_grad_(False)
    for layer in model.model.layers:
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            old = getattr(layer.self_attn, name)
            setattr(layer.self_attn, name, Projection(old.weight, packed))
        layer.block_sparse_moe.experts = Experts(layer.block_sparse_moe.experts, packed)
    if packed:
        head = Projection(model.lm_head.weight, True, False)
        model.lm_head = head
        model.model.embed_tokens = PackedEmbedding(head)
        # Replace the original dense parameter with a zero-sized placeholder
        # accepted by torch parametrization; packed buffers carry all values.
        from torch.nn.utils import parametrize

        for module in list(model.modules()):
            if type(module).__name__ in ("GraniteMoeRMSNorm", "GraniteMoeTopKRouter"):
                value = SmallWeight(module.weight.detach())
                module.weight = nn.Parameter(
                    module.weight.new_empty(0), requires_grad=False
                )
                parametrize.register_parametrization(
                    module, "weight", value, unsafe=True
                )
    if empty:
        model.to_empty(device="cuda")
        rotary = model.model.rotary_emb
        inv, rotary.attention_scaling = rotary.compute_default_rope_parameters(
            model.config, device="cuda"
        )
        rotary.inv_freq.copy_(inv)
        rotary.original_inv_freq.copy_(inv)
        for module in model.modules():
            if isinstance(module, Projection) and hasattr(module, "a"):
                module.reset()
    return model

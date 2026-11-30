"""Authoritative NVFP4 LoRA storage with transient differentiable BF16 views."""

import hashlib
from contextlib import contextmanager

import torch
import triton
import triton.language as tl
from torch import nn


@triton.jit
def unpack_element(q, scales, gains, idx, expert, mask):
    byte = tl.load(q + idx // 2, mask, 0)
    code = (byte >> ((idx & 1) * 4)) & 15
    mag = code & 7
    # Values 0, .5, 1, 1.5, 2, 3, 4 and 6.
    v = tl.where(mag <= 4, mag * 0.5, tl.where(mag == 7, 6.0, mag - 2.0))
    v = tl.where((code & 8) != 0, -v, v)
    scale = tl.load(scales + idx // 16, mask, 0).to(tl.float8e4nv, bitcast=True)
    return ((v * scale.to(tl.float32)) * tl.load(gains + expert)).to(tl.bfloat16)


@triton.jit
def _decode(q, s, g, out, stride: tl.constexpr, block: tl.constexpr):
    e = tl.program_id(1)
    pos = tl.program_id(0) * block + tl.arange(0, block)
    idx = e * stride + pos
    tl.store(out + idx, unpack_element(q, s, g, idx, e, pos < stride), pos < stride)


@triton.jit
def _encode(
    x,
    q,
    s,
    old_g,
    new_g,
    step,
    stride: tl.constexpr,
    key: tl.constexpr,
    preserve: tl.constexpr,
    block: tl.constexpr,
):
    e = tl.program_id(1)
    pos = tl.program_id(0) * block + tl.arange(0, block)
    idx = e * stride + pos
    values = tl.load(x + idx, pos < stride, 0.0).to(tl.float32)
    maximum = tl.max(tl.reshape(tl.abs(values), (block // 16, 16)), 1)
    g = tl.load(new_g + e)
    scale = tl.minimum(maximum / (6.0 * g), 448.0).to(tl.float8e4nv)
    tile = (
        e * (stride // 16)
        + tl.program_id(0) * (block // 16)
        + tl.arange(0, block // 16)
    )
    if preserve:
        prev = tl.load(s + tile, tile < (e + 1) * (stride // 16), 0).to(
            tl.float8e4nv, bitcast=True
        )
        prev = tl.minimum(prev.to(tl.float32) * tl.load(old_g + e) / g, 448.0).to(
            tl.float8e4nv
        )
        scale = tl.where(
            maximum <= 6.0 * prev.to(tl.float32) * g,
            prev.to(tl.float32),
            scale.to(tl.float32),
        ).to(tl.float8e4nv)
    tl.store(
        s + tile, scale.to(tl.uint8, bitcast=True), tile < (e + 1) * (stride // 16)
    )
    factor = (scale.to(tl.float32) * g)[:, None]
    values2 = tl.reshape(values, (block // 16, 16))
    mag = tl.reshape(
        tl.minimum(tl.abs(values2) / tl.where(factor > 0, factor, 1.0), 6.0), (block,)
    )
    lo = tl.where(
        mag < 2.0,
        (mag * 2.0).to(tl.int32),
        tl.where(mag < 3.0, 4, tl.where(mag < 4.0, 5, 6)),
    )
    lower = tl.where(lo <= 4, lo * 0.5, lo - 2.0)
    gap = tl.where(lo < 4, 0.5, tl.where(lo == 6, 2.0, 1.0))
    seed = tl.load(step).to(tl.uint64) * 0x9E3779B97F4A7C15 + key
    draw = tl.rand(seed, idx.to(tl.uint32))
    code = (lo + (draw < (mag - lower) / gap).to(tl.int32)) | tl.where(values < 0, 8, 0)
    left, right = tl.split(tl.reshape(code, (block // 2, 2)))
    pairs = (
        e * (stride // 2) + tl.program_id(0) * (block // 2) + tl.arange(0, block // 2)
    )
    tl.store(q + pairs, left | (right << 4), pairs < (e + 1) * (stride // 2))


class PackedFactor(nn.Module):
    def __init__(self, value, key):
        super().__init__()
        e, m, k = value.shape
        if k % 16 or value.numel() >= 2**31:
            raise ValueError(
                "NVFP4 adapter requires aligned rows and int32 element offsets"
            )
        self.key = key
        for name, shape, dtype in (
            ("codes", (e, m, k // 2), torch.uint8),
            ("scales", (e, m, k // 16), torch.uint8),
            ("gain", (e,), torch.float32),
        ):
            self.register_buffer(
                name,
                torch.empty(shape, device=value.device, dtype=dtype),
                persistent=False,
            )
        self.encode(
            value.detach(),
            torch.zeros((), device=value.device, dtype=torch.int64),
            False,
        )

    def values(self):
        return (self.codes, self.scales, self.gain)

    def decode(self):
        e, m, k2 = self.codes.shape
        out = torch.empty(
            (e, m, k2 * 2), device=self.codes.device, dtype=torch.bfloat16
        )
        _decode[(triton.cdiv(m * k2 * 2, 512), e)](*self.values(), out, m * k2 * 2, 512)
        return out

    @torch.no_grad()
    def encode(self, value, step, preserve):
        e, m, k = value.shape
        # The per-expert reduction never materializes an FP32 factor.
        g = (
            value.detach()
            .norm(p=float("inf"), dim=(1, 2))
            .float()
            .clamp_min_(1e-20)
            .div_(2688)
        )
        if preserve:
            g = torch.maximum(self.gain, g)
        _encode[(triton.cdiv(m * k, 512), e)](
            value,
            *self.values(),
            g,
            step,
            m * k,
            self.key,
            preserve,
            512,
            enable_fp_fusion=False,
        )
        self.gain.copy_(g)


class PackedAdapters:
    def __init__(self, model, seed, round_number, policy="refit", kernel="decoded"):
        from inkling_weights import InklingProjection

        self.entries = []
        self.direct = set()
        self.routed = set()
        self.policy = policy
        self.kernel = kernel
        self.active = False
        for name, layer in model.named_modules():
            if isinstance(layer, InklingProjection) and layer.rank:
                for leaf in ("a", "b"):
                    value = getattr(layer, leaf)
                    full = f"{name}.{leaf}"
                    key = int.from_bytes(
                        hashlib.sha256(
                            f"{seed}/{round_number}/{full}".encode()
                        ).digest()[:4],
                        "little",
                    )
                    packed = PackedFactor(value, key)
                    delattr(layer, leaf)
                    setattr(layer, "packed_" + leaf, packed)
                    self.entries.append((full, layer, leaf, packed))
                    if kernel in ("direct", "hybrid") and name.endswith(
                        (".experts.up", ".experts.down")
                    ):
                        experts = model.get_submodule(name.rsplit(".", 1)[0])
                        if (
                            layer.rank == 16
                            and experts.grouped_products
                            and experts.tiled_adapter == "ordered-grad"
                            and not layer.reference
                            and layer.rows == layer.master.codes.size(1)
                        ):
                            self.routed.add(full)
                            if kernel == "direct" or (
                                name.endswith(".experts.down")
                                and leaf == "a"
                                and value.size(-1) == 1152
                            ):
                                self.direct.add(full)
        if not self.entries:
            raise ValueError("model has no adapters")
        self.iteration = torch.zeros(
            (), device=self.entries[0][3].gain.device, dtype=torch.int64
        )

    @contextmanager
    def materialize(self, training):
        if self.active:
            raise RuntimeError("adapter views already materialized")
        self.active = True
        try:
            for name, layer, leaf, p in self.entries:
                if training and name in self.direct:
                    e, m, k = p.codes.shape
                    view = (
                        torch.empty(1, device=p.codes.device, dtype=torch.bfloat16)
                        .expand(e, m, k * 2)
                        .detach()
                        .requires_grad_()
                    )
                    view._packed_proxy = True
                else:
                    view = p.decode().requires_grad_(training)
                if self.kernel == "fused" and training:
                    view._expansion_factor = p
                if training and name in self.routed:
                    view._packed_route = True
                setattr(layer, leaf, view)
            yield
        finally:
            for _, layer, leaf, _ in self.entries:
                layer.__dict__.pop(leaf, None)
            self.active = False

    def inventory_at_boundary(self, optimizer):
        leaves = sum(
            leaf in vars(layer) or leaf in layer._parameters
            for _, layer, leaf, _ in self.entries
        )
        if (
            self.active
            or leaves
            or optimizer.impl.state
            or optimizer.impl.param_groups[0]["params"]
        ):
            raise RuntimeError("decoded adapter leaves survived the optimizer boundary")
        return {
            "factors": len(self.entries),
            "decoded_factor_attributes": leaves,
            "optimizer_parameter_references": len(
                optimizer.impl.param_groups[0]["params"]
            ),
            "packed_bytes": sum(
                v.numel() * v.element_size()
                for _, _, _, p in self.entries
                for v in p.values()
            ),
            "moment_bytes": sum(
                v.numel() * v.element_size()
                for d in optimizer.moments.values()
                for v in d.values()
            ),
            "optimizer_steps": int(self.iteration),
        }

    def tensors(self):
        return {
            name: dict(zip(("codes", "scales", "gain"), p.values(), strict=True))
            for name, _, _, p in self.entries
        }

    def load(self, saved):
        here = self.tensors()
        if saved.keys() != here.keys():
            raise ValueError("packed adapter names differ")
        for name, values in here.items():
            if values.keys() != saved[name].keys():
                raise ValueError("packed adapter fields differ")
            for field, dest in values.items():
                source = saved[name][field]
                if source.shape != dest.shape or source.dtype != dest.dtype:
                    raise ValueError(f"incompatible packed adapter {name}.{field}")
        for name, values in here.items():
            for field, dest in values.items():
                dest.copy_(saved[name][field])


class PackedAdamW:
    """Use fused AdamW on temporary decoded leaves; retain only moments and counters."""

    def __init__(self, packed, lr, capturable):
        self.packed = packed
        self.moments = {}
        self.capture_diagnostic = False
        self.profile_next = False
        self.phase_events = None
        self.audit = None
        self.expert_grad = None
        self.impl = torch.optim.AdamW(
            [{"params": []}], lr=lr, fused=True, capturable=capturable
        )

    def zero_grad(self, set_to_none=True):
        if self.packed.active:
            self.impl.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self):
        group = self.impl.param_groups[0]
        self.packed.iteration.add_(1)
        staged = {}
        marks = (
            [torch.cuda.Event(enable_timing=True) for _ in range(4)]
            if self.profile_next
            else None
        )
        if marks:
            marks[0].record()
        try:
            for name, layer, leaf, p in self.packed.entries:
                v = getattr(layer, leaf)
                if v.grad is None:
                    continue
                if self.capture_diagnostic and name.endswith(
                    "layers.6.mlp.experts.up.b"
                ):
                    self.expert_grad = v.grad.abs().amax((1, 2))
                if getattr(v, "_packed_proxy", False):
                    grad = v.grad
                    v = p.decode()
                    v.grad = grad
                staged[name] = v
                group["params"].append(v)
                if name in self.moments:
                    self.impl.state[v] = self.moments[name]
            if marks:
                marks[1].record()
            self.impl.step()
            if marks:
                marks[2].record()
            for name, layer, leaf, p in self.packed.entries:
                v = staged.get(name)
                if v is not None:
                    self.moments[name] = self.impl.state.pop(v)
                    if self.audit is not None:
                        self.audit(name, p, v, self.packed.iteration)
                    p.encode(v, self.packed.iteration, self.packed.policy == "preserve")
            if marks:
                marks[3].record()
                self.phase_events = marks
        finally:
            group["params"].clear()
            self.impl.state.clear()

    def state_dict(self):
        return {"iteration": self.packed.iteration, "moments": self.moments}

    def load_state_dict(self, state):
        if (
            set(state) != {"moments", "iteration"}
            or state["iteration"].shape != torch.Size([])
            or state["iteration"].dtype != torch.int64
        ):
            raise ValueError("invalid packed optimizer iteration")
        factors = {n: p for n, _, _, p in self.packed.entries}
        if not state["moments"].keys() <= factors.keys():
            raise ValueError("unknown adapter optimizer state")
        for n, entry in state["moments"].items():
            e, m, k = factors[n].codes.shape
            if (
                set(entry) != {"step", "exp_avg", "exp_avg_sq"}
                or entry["step"].numel() != 1
            ):
                raise ValueError(f"invalid AdamW state for {n}")
            if any(
                entry[key].shape != (e, m, 2 * k) or entry[key].dtype != torch.bfloat16
                for key in ("exp_avg", "exp_avg_sq")
            ):
                raise ValueError(f"invalid AdamW moments for {n}")
        self.packed.iteration.copy_(state["iteration"])
        self.moments = {
            n: {k: v.to(factors[n].gain.device) for k, v in entry.items()}
            for n, entry in state["moments"].items()
        }

"""GB10 regression checks for native row-scaled projections and loop semantics."""

import argparse
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import nn
from transformers import AutoConfig, AutoTokenizer, Inkling2LoopForCausalLM

from inkling_model import (
    add_adapters,
    convert_experts,
    convert_linears,
    convert_rest,
    load_packed,
    save_packed,
)
from inkling_weights import InklingProjection, RowMaster, token_operands
from native import trace_launches
from weights import decode


def native_projection():
    torch.manual_seed(147)
    master = RowMaster.from_float(
        torch.randn(3, 256, 128, device="cuda", dtype=torch.bfloat16)
    )
    native = InklingProjection(master, 256, 16)
    control = copy.deepcopy(native)
    control.reference = True
    x = torch.randn(3, 13, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    with torch.no_grad():
        lhs, gain = token_operands(x)
        isolated, one_gain = token_operands(x[:, :1])
        assert torch.equal(lhs[0][:, :1], isolated[0]) and torch.equal(
            lhs[1][:, :1], isolated[1]
        )
        assert torch.equal(gain[:, :1], one_gain)
        actual = decode(*lhs) * gain
        blocks = x.detach().float().unflatten(-1, (-1, 16))
        levels = x.new_tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float32)
        errors = []
        for denominator in (4, 6):
            s = (
                (blocks.abs().amax(-1) / (denominator * gain))
                .clamp(max=448)
                .to(torch.float8_e4m3fn)
            )
            effective = s.float() * gain
            scaled = blocks.abs() / torch.where(effective > 0, effective, 1).unsqueeze(
                -1
            )
            errors.append(
                (
                    (scaled.unsqueeze(-1) - levels).abs().amin(-1)
                    * effective.unsqueeze(-1)
                ).sum(-1)
            )
        observed = (actual.unflatten(-1, (-1, 16)) - blocks).abs().sum(-1)
        torch.testing.assert_close(
            observed, torch.minimum(*errors), atol=2e-5, rtol=2e-5
        )
    dy = torch.randn(3, 13, 256, device="cuda", dtype=torch.bfloat16)
    with trace_launches() as trace:
        val = native(x)
        grad = torch.autograd.grad(val, x, dy)[0]
    reference = control(x)
    ref_grad = torch.autograd.grad(reference, x, dy)[0]

    def error(a, b):
        return ((a - b).float().norm() / b.float().norm()).item()

    forward, backward = error(val, reference), error(grad, ref_grad)
    assert max(forward, backward) < 0.015 and len(trace) == 2, (
        forward,
        backward,
        len(trace),
    )
    native.b.data[0].normal_(0, 0.1)
    before = copy.deepcopy(native)
    assert native.master.transpose_codes is not None
    assert before.master.transpose_codes is None
    generator = torch.Generator(device="cuda").manual_seed(324)
    count, active = master.merge(native.a, native.b, native.factor, generator)
    assert active == [0] and count.item() > 0
    for name in ("codes", "scales", "global_scale"):
        assert torch.equal(getattr(before.master, name)[1:], getattr(master, name)[1:])
    twin = copy.deepcopy(before)
    twin.master.merge(
        twin.a, twin.b, twin.factor, torch.Generator(device="cuda").manual_seed(324)
    )
    assert all(
        torch.equal(a, b)
        for a, b in zip(
            master.state_dict().values(), twin.master.state_dict().values(), strict=True
        )
    )
    return {
        "native_forward_rel_l2": forward,
        "native_input_grad_rel_l2": backward,
        "native_launches": len(trace),
        "changed_codes": count.item(),
        "untouched_experts": 2,
    }


class PerPass(nn.Module):
    """Reference with independent copies, used only for the gradient identity test."""

    def __init__(self, shared):
        super().__init__()
        self.copies = nn.ModuleList([copy.deepcopy(shared) for _ in range(3)])
        self.calls = 0

    def forward(self, x):
        layer = self.copies[self.calls]
        self.calls += 1
        return layer(x)


def reduced_model(model_dir):
    torch.manual_seed(79)
    cfg = AutoConfig.from_pretrained(model_dir).text_config
    cfg.hidden_size, cfg.moe_intermediate_size = 64, 64
    cfg.head_dim = cfg.swa_head_dim = 16
    cfg.num_attention_heads = cfg.swa_num_attention_heads = 4
    cfg.num_key_value_heads = cfg.swa_num_key_value_heads = 2
    cfg.n_routed_experts, cfg.num_experts_per_tok = 4, 2
    cfg.vocab_size = cfg.unpadded_vocab_size = 256
    cfg.eos_token_id = 2
    with torch.device("cuda"):
        model = Inkling2LoopForCausalLM(cfg).eval().requires_grad_(False)
    keep = model._keep_in_fp32_modules_strict
    for name, tensor in list(model.named_parameters()) + list(model.named_buffers()):
        if tensor.is_floating_point() and not any(part in name for part in keep):
            tensor.data = tensor.data.bfloat16()
    # A nonzero message path exercises gradients through earlier passes even on a
    # random reduced-width model. The topology and cache window are the release's.
    for name, param in model.named_parameters():
        if "message_gate" in name and not param.any():
            param.normal_(std=0.025)
    return model


def loop_test(model_dir):
    model = reduced_model(model_dir)
    q_proj = model.model.layers[6].self_attn.q_proj
    q_proj.linear = InklingProjection(
        RowMaster.from_float(q_proj.linear.weight), 64, rank=16
    )
    q_proj.linear.b.data.normal_(std=0.05)
    ref = copy.deepcopy(model)
    split = PerPass(ref.model.layers[6].self_attn.q_proj.linear)
    ref.model.layers[6].self_attn.q_proj.linear = split
    ids = torch.randint(0, 256, (1, 16), device="cuda")
    grads = []
    for network in (model, ref):
        logits = network(ids, use_cache=False).logits
        logits.float().square().mean().backward()
        grads.append(logits.detach())
    assert split.calls == 3
    torch.testing.assert_close(*grads, atol=0, rtol=0)
    rel = {}
    for name in ("a", "b"):
        tied = getattr(q_proj.linear, name).grad.float()
        pieces = [getattr(layer, name).grad.float() for layer in split.copies]
        per_pass_norm = [x.norm().item() for x in pieces]
        assert min(per_pass_norm) > 0
        expected = sum(pieces)
        err = ((tied - expected).norm() / expected.norm()).item()
        assert err < 0.015
        rel[name] = {"rel_l2": err, "pass_grad_norm": per_pass_norm}
    with torch.inference_mode():
        ids = torch.randint(0, 256, (1, 1027), device="cuda")
        warm = model(ids[:, :1023], use_cache=True, logits_to_keep=1)
        cache = warm.cache
        cached = []
        for i in range(1023, 1027):
            out = model(
                ids[:, i : i + 1], cache=cache, use_cache=True, logits_to_keep=1
            )
            cache = out.cache
            cached.append(out.logits)
        expected = model(ids, use_cache=False, logits_to_keep=4).logits
        observed = torch.cat(cached, dim=1)
        cache_err = (
            (observed - expected).float().norm() / expected.float().norm()
        ).item()
        if cache_err > 0.1:
            raise AssertionError(f"window-boundary logit relative L2 {cache_err}")
    return {
        "shared_passes": split.calls,
        "gradient_identity": rel,
        "window_cache_rel_l2": cache_err,
    }


def checkpoint_test(model_dir):
    model = reduced_model(model_dir)
    convert_experts(model, 0, 24)
    convert_linears(model)
    dtypes = convert_rest(model)
    assert not any(p.numel() for p in model.parameters())
    ids = torch.arange(12, device="cuda")[None]
    with torch.no_grad():
        expected = model(ids, use_cache=False).logits
    with TemporaryDirectory() as folder:
        path = Path(folder) / "packed"
        save_packed(model, dtypes, AutoTokenizer.from_pretrained(model_dir), path)
        restored, restored_dtypes = load_packed(path)
        assert dtypes == restored_dtypes
        with torch.no_grad():
            actual = restored(ids, use_cache=False).logits
        torch.testing.assert_close(expected, actual, rtol=0, atol=0)
        add_adapters(restored)
        restored(ids, use_cache=False).logits.float().square().mean().backward()
        gradients = restored.model.layers[6].mlp.experts.up.b.grad
        assert gradients.abs().max() > 0
    return {
        "packed_reload_max_abs": (expected - actual).abs().max().item(),
        "routed_experts_with_gradient": int(
            gradients.abs().amax((1, 2)).count_nonzero()
        ),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    args = p.parse_args()
    print(
        json.dumps(
            {
                "projection": native_projection(),
                "reduced_width_loop": loop_test(args.model),
                "reduced_width_checkpoint": checkpoint_test(args.model),
            },
            indent=2,
        )
    )

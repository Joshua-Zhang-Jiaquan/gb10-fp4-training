"""Compare the residual CUDA paths with the pinned FP32 training operations."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopMessageAttentionResidual,
    Inkling2LoopMessageGate,
)

from inkling_message import set_message_mix
from inkling_residual import (
    JoinedNorm,
    ResidualAttention,
    normalized,
    set_joined_residual,
)


def mix(states, query):
    q = query.expand(*states.shape[:-2], -1, -1)
    return ((q @ states.mT) * (states.size(-1) ** -0.5)).softmax(-1) @ states


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class ResidualTests(unittest.TestCase):
    def test_message_source_reuse(self):
        config = SimpleNamespace(
            loop_layer_index_start=0,
            loop_layer_index_end=4,
            hidden_size=128,
            _attn_implementation="eager",
        )
        layer = (
            Inkling2LoopMessageAttentionResidual(config).cuda().requires_grad_(False)
        )
        layer.query.normal_()
        b = torch.randn(1, 32, 2, 128, device="cuda", requires_grad=True)
        p = torch.randn_like(b[:, :, 0], requires_grad=True)
        original = layer.forward
        set_joined_residual(layer, "reuse")
        with patch("inkling_residual.normalized", wraps=normalized) as calls:
            for i, expected_calls in enumerate((1, 1, 2, 2)):
                if i == 2:
                    with torch.no_grad():
                        p.add_(1)
                actual = layer(b, p, i)
                expected = original(b, p, i)
                dy = torch.randn_like(actual)
                for a, z in zip(
                    (actual, *torch.autograd.grad(actual, (b, p), dy)),
                    (expected, *torch.autograd.grad(expected, (b, p), dy)),
                    strict=True,
                ):
                    torch.testing.assert_close(a, z, rtol=0, atol=0)
                self.assertEqual(calls.call_count, expected_calls)
            layer(b, p, 1)
            self.assertEqual(calls.call_count, 3)

    def test_message_gate(self):
        torch.manual_seed(713)
        gate = Inkling2LoopMessageGate(
            SimpleNamespace(hidden_size=256, loop_gate_rank=16, rms_norm_eps=1e-6)
        ).cuda()
        gate.requires_grad_(False)
        gate.down_proj.bfloat16()
        hidden = torch.randn(
            2, 32, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True
        )
        strided = (
            torch.randn(2, 256, 32, device="cuda").transpose(-1, -2).requires_grad_()
        )
        for message in (strided, strided.detach().contiguous().requires_grad_()):
            set_message_mix(gate, False)
            ref = gate(hidden, message)
            dy = torch.randn_like(ref)
            expected = torch.autograd.grad(ref, (hidden, message), dy)
            for mode in (
                True,
                "derivative",
                "edges",
                "strided",
                "joined",
                "native-joined",
                "gate-edges",
                "paired-forward",
                "branch-remat",
                "gate-remat",
            ):
                set_message_mix(gate, mode)
                out = gate(hidden, message)
                actual = torch.autograd.grad(out, (hidden, message), dy)
                for name, a, b in zip(
                    ("out", "hidden", "message"),
                    (out, *actual),
                    (ref, *expected),
                    strict=True,
                ):
                    with self.subTest(
                        mode=mode, name=name, contiguous=message.is_contiguous()
                    ):
                        torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_strided_gate_inverse(self):
        from inkling_message import GateInverse

        torch.manual_seed(772)
        for width in (128, 384, 2304):
            x = torch.randn(2, 5, 16, width, device="cuda")[:, 2].requires_grad_()
            inv = GateInverse.apply(x, 1e-6)
            expected = torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)
            di = torch.randn(2, 16, 2, device="cuda")[:, :, 1:]
            torch.testing.assert_close(inv, expected, rtol=0, atol=0)
            torch.testing.assert_close(
                torch.autograd.grad(inv, x, di)[0],
                torch.autograd.grad(expected, x, di)[0],
                rtol=0,
                atol=0,
            )

    def test_stack_and_attention(self):
        torch.manual_seed(718)
        for width, count, queries in (
            (128, 0, 1),
            (256, 2, 4),
            (2304, 4, 3),
            (2304, 1, 1),
            (2304, 2, 2),
            (2304, 3, 4),
        ):
            for bd, pd in (
                (torch.bfloat16, torch.float32),
                (torch.float32, torch.bfloat16),
                (torch.float32, torch.float32),
                (torch.bfloat16, torch.bfloat16),
            ):
                with self.subTest(
                    width=width, count=count, queries=queries, blocks=bd, partial=pd
                ):
                    blocks = torch.randn(
                        2, 16, count + 2, width, device="cuda", dtype=bd
                    )[:, :, :count].requires_grad_()
                    partial = torch.randn(
                        2, 16, width, device="cuda", dtype=pd
                    ).requires_grad_()
                    query = torch.randn(queries, width, device="cuda")

                    x = torch.cat((blocks, partial.unsqueeze(-2)), -2).float()
                    states = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)
                    ref = mix(states, query)
                    dy = torch.randn(2, 16, width, queries, device="cuda").transpose(
                        -1, -2
                    )
                    expected = torch.autograd.grad(ref, (blocks, partial), dy)
                    for y in (
                        mix(JoinedNorm.apply(blocks, partial, 1e-6), query),
                        ResidualAttention.apply(blocks, partial, query, 1e-6, "remat"),
                        ResidualAttention.apply(blocks, partial, query, 1e-6, "mix"),
                        ResidualAttention.apply(blocks, partial, query, 1e-6, "block"),
                        ResidualAttention.apply(blocks, partial, query, 1e-6, "direct"),
                    ):
                        grads = torch.autograd.grad(y, (blocks, partial), dy)
                        for got, want in zip(
                            (y, *grads), (ref, *expected), strict=True
                        ):
                            torch.testing.assert_close(got, want, atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()

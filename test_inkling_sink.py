import unittest

import torch
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopSlidingAttention,
)

from inkling_sink import CompactSinkSoftmax, SinkSoftmax, sink_attention


class SinkTests(unittest.TestCase):
    def test_relative_rows_match_materialized_bias_and_gradients(self):
        from inkling_relative import RelativeBias

        torch.manual_seed(912)
        batch, heads, queries, width = 2, 3, 19, 512

        def rnd(*shape):
            return torch.randn(
                *shape, device="cuda", dtype=torch.bfloat16, requires_grad=True
            )

        scores = rnd(batch, heads, queries, width)
        raw = rnd(batch, queries, heads, width).transpose(1, 2)
        sinks = rnd(batch, queries, heads, 1).transpose(1, 2)
        dy = rnd(batch, queries, heads, width).transpose(1, 2).detach()
        q = torch.arange(queries, device="cuda")
        k = torch.arange(width, device="cuda")
        for offset in (-700, -8, 0, 505, 1024):
            distance = (q + offset)[:, None] - k
            for dtype in (None, torch.float32, torch.bfloat16):
                mask = (
                    None
                    if dtype is None
                    else torch.randn(queries, width, device="cuda", dtype=dtype)
                )
                ref = CompactSinkSoftmax.apply(
                    scores, RelativeBias.apply(raw, distance, True), mask, sinks, 0.088
                )
                out = CompactSinkSoftmax.apply(
                    scores, raw, mask, sinks, 0.088, distance
                )
                torch.testing.assert_close(out, ref, rtol=0, atol=0)
                for actual, expected in zip(
                    torch.autograd.grad(out, (scores, raw, sinks), dy),
                    torch.autograd.grad(ref, (scores, raw, sinks), dy),
                    strict=True,
                ):
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_native_head_clip(self):
        from inkling_head_clip import NativeHeadClip

        torch.manual_seed(1711)
        for width in (16, 128):
            w = torch.randn(7, width, device="cuda")
            for dtype in (torch.float32, torch.bfloat16):
                x = torch.randn(2, 37, 7, width, device="cuda", dtype=dtype)
                x[0, 0] = 0
                x[0, 1:] *= 0.01
                x.requires_grad_()
                z = x.float() * w
                n = torch.linalg.vector_norm(z, dim=-1, keepdim=True)
                expected = (z * (1.5 / (n + 1e-6)).clamp(max=1)).to(dtype)
                actual = NativeHeadClip.apply(x, w, 1.5)
                dy = torch.randn_like(x.transpose(1, 2)).transpose(1, 2)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                torch.testing.assert_close(
                    torch.autograd.grad(actual, x, dy)[0],
                    torch.autograd.grad(expected, x, dy)[0],
                    rtol=0,
                    atol=0,
                )

    def test_fused_head_clip(self):
        from inkling_head_clip import HeadClip

        torch.manual_seed(701)
        for width in (16, 128):
            z = torch.randn(2, 33, 8, width, device="cuda")
            z[0, 0] = 0
            z[0, 1:] *= 0.01
            z.requires_grad_()
            for dtype in (torch.bfloat16, torch.float32):
                norm = torch.linalg.vector_norm(z, dim=-1, keepdim=True)
                expected = (z * (1.5 / (norm + 1e-6)).clamp(max=1)).to(dtype)
                dy = torch.randn_like(expected.transpose(1, 2)).transpose(1, 2)
                value = HeadClip.apply(z, 1.5, dtype)
                torch.testing.assert_close(value, expected, rtol=0, atol=0)
                torch.testing.assert_close(
                    torch.autograd.grad(value, z, dy)[0],
                    torch.autograd.grad(expected, z, dy)[0],
                    rtol=0,
                    atol=0,
                )

    def test_shared_kv_training_with_learned_bias_and_sink(self):
        torch.manual_seed(937)
        module = Inkling2LoopSlidingAttention.__new__(Inkling2LoopSlidingAttention)
        torch.nn.Module.__init__(module)
        module.num_key_value_groups = 3
        module._sink_ordered = True

        def rand(*shape):
            return torch.randn(
                *shape, device="cuda", dtype=torch.bfloat16, requires_grad=True
            )

        q = rand(1, 512, 24, 128).transpose(1, 2)
        k, v = (rand(1, 512, 8, 128).transpose(1, 2) for _ in range(2))
        bias, sink = rand(1, 24, 512, 512), rand(1, 24, 512, 1)
        mask = torch.full((512, 512), -float("inf"), device="cuda").triu_(1)
        dy = torch.randn_like(q.transpose(1, 2))

        def execute(shared):
            module._sink_shared_kv = shared
            output, _ = sink_attention(
                module, q, k, v, mask, 128**-0.5, position_bias=bias, sinks=sink
            )
            return output, *torch.autograd.grad(output, (q, k, v, bias, sink), dy)

        for a, b in zip(execute(False), execute(True), strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_probabilities_and_learned_gradients(self):
        torch.manual_seed(629)
        for k in (31, 32, 127, 255, 511, 512, 1023, 1025):
            n, h, q = 2, 3, 65

            def rand(*shape):
                return torch.randn(
                    shape, device="cuda", dtype=torch.bfloat16, requires_grad=True
                )

            scores = rand(n, h, q, k)
            bias = rand(n, q, h, k).transpose(1, 2)
            sink = rand(n, q, h).transpose(1, 2).unsqueeze(-1)
            mask = torch.randn(n, 1, q, k, device="cuda").masked_fill(
                torch.arange(k, device="cuda") % 7 == 0, -float("inf")
            )
            scale = 128**-0.5
            for m in (None, mask, mask.bfloat16()):
                v = scores * scale + bias
                if m is not None:
                    v = v + m
                ref = torch.cat((v, sink), -1).float().softmax(-1)[..., :-1].bfloat16()
                dy = rand(n, q, h, k).transpose(1, 2).detach()
                expected = (ref, *torch.autograd.grad(ref, (scores, bias, sink), dy))
                for ordered in (False, True, "compact") if k == 512 else (False, True):
                    got = (
                        CompactSinkSoftmax.apply(scores, bias, m, sink, scale)
                        if ordered == "compact"
                        else SinkSoftmax.apply(scores, bias, m, sink, scale, ordered)
                    )
                    for a, b in zip(
                        (got, *torch.autograd.grad(got, (scores, bias, sink), dy)),
                        expected,
                        strict=True,
                    ):
                        torch.testing.assert_close(a, b, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()

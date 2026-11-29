import unittest

import torch
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopSlidingAttention,
)

from inkling_sink import CompactSinkSoftmax, SinkSoftmax, sink_attention


class SinkTests(unittest.TestCase):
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

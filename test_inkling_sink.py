import unittest

import torch

from inkling_sink import SinkSoftmax


class SinkTests(unittest.TestCase):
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
                for ordered in (False, True):
                    got = SinkSoftmax.apply(scores, bias, m, sink, scale, ordered)
                    for a, b in zip(
                        (got, *torch.autograd.grad(got, (scores, bias, sink), dy)),
                        expected,
                        strict=True,
                    ):
                        torch.testing.assert_close(a, b, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()

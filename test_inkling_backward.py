"""Gradient tests for Inkling's consecutive relative positions and frozen convolution."""

import unittest

import torch
from torch.nn import functional as F

from inkling_relative import RelativeBias
from inkling_short_conv import FrozenCausalConv


class BackwardTests(unittest.TestCase):
    def test_relative_bias(self):
        torch.manual_seed(246)
        for q, keys, extent, offset in (
            (33, 33, 64, 0),
            (7, 73, 32, 66),
            (1, 1025, 1024, 1024),
        ):
            distance = (
                torch.arange(q, device="cuda")[:, None]
                + offset
                - torch.arange(keys, device="cuda")[None, :]
            )
            for dtype in (torch.float32, torch.bfloat16):
                scores = (
                    torch.randn(2, q, 3, extent, device="cuda", dtype=dtype)
                    .transpose(1, 2)
                    .requires_grad_()
                )
                ref = scores.gather(
                    -1, distance.clamp(0, extent - 1).expand(2, 3, q, keys)
                )
                ref = ref.masked_fill((distance < 0) | (distance >= extent), 0)
                y = RelativeBias.apply(scores, distance)
                dy = torch.randn(2, keys, 3, q, device="cuda", dtype=dtype).permute(
                    0, 2, 3, 1
                )
                torch.testing.assert_close(y, ref, rtol=0, atol=0)
                torch.testing.assert_close(
                    torch.autograd.grad(y, scores, dy)[0],
                    torch.autograd.grad(ref, scores, dy)[0],
                    rtol=0,
                    atol=0,
                )

    def test_conv_input_gradient(self):
        torch.manual_seed(83)
        for length, channels in ((1, 7), (3, 17), (17, 257), (512, 256)):
            x = torch.randn(2, length, channels, device="cuda", requires_grad=True)
            weight = torch.randn(channels, 1, 4, device="cuda")
            y = FrozenCausalConv.apply(x, weight)
            ref = F.conv1d(x.transpose(1, 2), weight, padding=3, groups=channels)[
                :, :, :length
            ].transpose(1, 2)
            dy = torch.randn(2, channels, length, device="cuda").transpose(1, 2)
            torch.testing.assert_close(y, ref, rtol=0, atol=0)
            torch.testing.assert_close(
                torch.autograd.grad(y, x, dy)[0],
                torch.autograd.grad(ref, x, dy)[0],
                rtol=1e-5,
                atol=2e-6,
            )


if __name__ == "__main__":
    unittest.main()

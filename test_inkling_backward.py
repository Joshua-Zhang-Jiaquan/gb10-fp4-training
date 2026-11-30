"""Gradient tests for Inkling's consecutive relative positions and frozen convolution."""

import math
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from torch.nn import functional as F

from inkling_relative import (
    RelativeBias,
    relative_forward,
    set_relative_bias,
    uncached_training_positions,
)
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
                dy = torch.randn(2, keys, 3, q, device="cuda", dtype=dtype).permute(
                    0, 2, 3, 1
                )
                expected = torch.autograd.grad(ref, scores, dy)[0]
                for query_major in (False, True):
                    y = RelativeBias.apply(scores, distance, query_major)
                    dx = torch.autograd.grad(y, scores, dy)[0]
                    torch.testing.assert_close(y, ref, rtol=0, atol=0)
                    torch.testing.assert_close(dx, expected, rtol=0, atol=0)
                    if query_major:
                        self.assertTrue(dx.transpose(1, 2).is_contiguous())

    def test_trim_width_and_cache(self):
        module = SimpleNamespace(forward=lambda *args: None)
        model = SimpleNamespace(
            model=SimpleNamespace(
                layers=[
                    SimpleNamespace(
                        self_attn=SimpleNamespace(relative_position_bias=module)
                    )
                ]
            )
        )
        set_relative_bias(model, "trim")
        q = torch.arange(65, device="cuda")[:, None]
        k = torch.arange(47, device="cuda")[None, :]
        distance = q - k
        self.assertEqual(module._relative_width(distance, 512), 128)
        self.assertEqual(module._relative_width(distance, 80), 80)
        distance.add_(128)
        self.assertEqual(module._relative_width(distance, 512), 256)
        self.assertEqual(module._relative_width(distance - 500, 512), 64)
        set_relative_bias(model, False)
        self.assertFalse(hasattr(module, "_relative_width"))

    def test_uncached_distance_bound(self):
        length = 65
        pos = torch.arange(length, device="cuda")
        distance = pos[:, None] - pos[None, :]
        data = torch.randn(1, length, 8, device="cuda", requires_grad=True)
        module = SimpleNamespace(
            linear=lambda x: x,
            norm=lambda x, _: x,
            num_heads=2,
            proj=torch.randn(4, 256, device="cuda"),
            _relative_mode="trim",
            _relative_width=Mock(return_value=128),
            training=True,
        )
        with patch.object(RelativeBias, "apply", wraps=RelativeBias.apply) as apply:
            expected = relative_forward(module, data, distance, pos)
            with uncached_training_positions(length):
                actual = relative_forward(module, data, distance, pos)
                self.assertEqual(apply.call_args.args[0].shape[-1], 128)
            module._relative_width.assert_called_once()
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            dy = torch.randn_like(expected)
            torch.testing.assert_close(
                torch.autograd.grad(actual, data, dy)[0],
                torch.autograd.grad(expected, data, dy)[0],
                rtol=0,
                atol=0,
            )
            # A cached offset outside the trainer context still uses the dynamic width.
            module._relative_width.return_value = 192
            relative_forward(module, data, distance + 64, pos)
            self.assertEqual(apply.call_args.args[0].shape[-1], 192)

    def test_fused_conv_edges(self):
        torch.manual_seed(692)
        for length, channels in ((1, 7), (3, 33), (17, 257), (512, 128)):
            for dtype in (torch.bfloat16, torch.float32):
                h = torch.randn(2, length + 1, channels, device="cuda", dtype=dtype)[
                    :, :length
                ].requires_grad_()
                w = torch.randn(channels, 1, 4, device="cuda")
                dy = torch.randn(
                    2, channels, length, device="cuda", dtype=dtype
                ).transpose(1, 2)
                mask = (torch.arange(length, device="cuda") % 3 != 2)[None, :, None]
                for masked in (False, True):
                    residual = h.float()
                    x = residual * mask if masked else residual
                    # All three paths take their derivative against the caller's original view.
                    ref = ((FrozenCausalConv.apply(x, w) + residual) / math.sqrt(5)).to(
                        dtype
                    )
                    (dh,) = torch.autograd.grad(ref, h, dy, retain_graph=True)
                    for mode in (
                        "forward",
                        "edges",
                        "joined",
                        "layout",
                        "layout-forward",
                        "layout-joined",
                        "tiled",
                    ):
                        if mode in ("joined", "layout-joined", "tiled") and masked:
                            continue
                        if mode in ("joined", "layout-joined", "tiled"):
                            y = FrozenCausalConv.apply(h, w, mode, None, dtype)
                        elif mode in ("edges", "layout"):
                            y = FrozenCausalConv.apply(x, w, mode, residual, dtype)
                        else:
                            y = (
                                (FrozenCausalConv.apply(x, w, mode) + residual)
                                / math.sqrt(5)
                            ).to(dtype)
                        with self.subTest(
                            length=length,
                            channels=channels,
                            dtype=dtype,
                            mode=mode,
                            masked=masked,
                        ):
                            torch.testing.assert_close(y, ref, atol=0, rtol=0)
                            torch.testing.assert_close(
                                torch.autograd.grad(y, h, dy, retain_graph=True)[0],
                                dh,
                                atol=0,
                                rtol=0,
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

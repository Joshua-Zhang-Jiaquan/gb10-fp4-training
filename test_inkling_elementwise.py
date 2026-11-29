"""CUDA checks for the opt-in expert activation, adapter storage and RMS kernels."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from inkling_grouped import adapter_tiles, tiled_adapter
from inkling_rms import FrozenRMS
from inkling_swiglu_lut import LookupSwiGLU, ReplaySwiGLU, ScalarLookupSwiGLU, tables
from inkling_weights import RowMaster


class ElementwiseTests(unittest.TestCase):
    def test_cancelling_gate_gradient(self):
        x = torch.empty(64, 2304, device="cuda", dtype=torch.bfloat16)
        x[:, :1152].fill_(-1.21875)
        x[:, 1152:].fill_(4.5)
        x.requires_grad_()
        g, u = (z.float() for z in x.chunk(2, -1))
        ref = (
            (torch.tanh(g / 4.0) * 4.0)
            * torch.sigmoid(g)
            * (torch.tanh(u / 25.0) * 25.0)
        ).bfloat16()
        dy = torch.full_like(ref, 0.0016326904296875)
        expected = torch.autograd.grad(ref, x, dy)[0]
        y = ScalarLookupSwiGLU.apply(x, 4.0, 25.0)
        torch.testing.assert_close(
            torch.autograd.grad(y, x, dy)[0], expected, rtol=0, atol=0
        )

    def test_native_transpose(self):
        torch.manual_seed(89)
        master = RowMaster(3, 192, 208, "cuda")
        master.codes.random_(0, 256)
        master.scales.random_(0, 127)
        master.global_scale.copy_(torch.tensor([0.0, 1.0e-31, 2.125], device="cuda"))
        with patch("inkling_weights.USE_NATIVE_TRANSPOSE", False):
            expected = master.operands(True)[:2]
        master._clear_derived()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with (
            patch("inkling_weights.USE_NATIVE_TRANSPOSE", True),
            torch.cuda.stream(stream),
        ):
            master.operands(True)
        for got, ref in zip(master.operands(True)[:2], expected, strict=True):
            torch.testing.assert_close(got, ref, rtol=0, atol=0)
        master._clear_derived()
        self.assertNotIn("_transpose_ready", master.__dict__)

    def test_lookup(self):
        torch.manual_seed(716)
        device = torch.device("cuda", torch.cuda.current_device())
        for gc, uc in ((4.0, 25.0), (10.0, 8.0)):
            # Initialize on another stream under inference mode before using autograd.
            with torch.cuda.stream(torch.cuda.Stream()), torch.inference_mode():
                tables(device, gc, uc)
            x = (
                torch.randn(41, 514, device=device, dtype=torch.bfloat16) * 8
            ).requires_grad_()
            g, u = (part.float() for part in x.chunk(2, -1))
            ref = (
                (torch.tanh(g / gc) * gc) * torch.sigmoid(g) * (torch.tanh(u / uc) * uc)
            ).bfloat16()
            y = LookupSwiGLU.apply(x, gc, uc)
            dy = torch.randn(257, 41, device=device, dtype=x.dtype).T
            torch.testing.assert_close(y, ref, rtol=0, atol=0)
            actual, expected = (torch.autograd.grad(v, x, dy)[0] for v in (y, ref))
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            replay = ReplaySwiGLU.apply(x, gc, uc)
            torch.testing.assert_close(
                torch.autograd.grad(replay, x, dy)[0], expected, rtol=0, atol=0
            )

    def test_compact_tiled_adapter(self):
        torch.manual_seed(82)
        counts = torch.tensor([0, 129, 0, 257, 11], device="cuda")
        groups = torch.arange(len(counts), device="cuda").repeat_interleave(counts)
        layout = adapter_tiles(groups, counts.cumsum(0, dtype=torch.int32))

        def rand(*shape):
            return torch.randn(
                *shape, device="cuda", dtype=torch.bfloat16, requires_grad=True
            )

        x, a, b = (
            rand(groups.numel(), 128),
            rand(len(counts), 16, 128),
            rand(len(counts), 256, 16),
        )
        layer = SimpleNamespace(a=a, b=b)
        ref = tiled_adapter(layer, x, layout, True)
        actual = tiled_adapter(layer, x, layout, "compact")
        dy = torch.randn_like(ref)
        for u, v in zip(
            (actual, *torch.autograd.grad(actual, (x, a, b), dy)),
            (ref, *torch.autograd.grad(ref, (x, a, b), dy)),
            strict=True,
        ):
            torch.testing.assert_close(u, v, rtol=0, atol=0)

    def test_frozen_rms(self):
        torch.manual_seed(812)
        for width in (257, 2304):
            for dtype in (torch.bfloat16, torch.float32):
                x = torch.randn(
                    9, width, device="cuda", dtype=dtype, requires_grad=True
                )
                for w in (None, torch.randn(width, device=x.device, dtype=dtype)):
                    xf = x.float()
                    norm = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + 1.0e-6)
                    ref = (norm if w is None else norm * w).to(dtype)
                    y = FrozenRMS.apply(x, w, 1.0e-6)
                    dy = torch.randn(width, 9, device=x.device, dtype=dtype).T
                    for u, v in (
                        (y, ref),
                        (
                            torch.autograd.grad(y, x, dy)[0],
                            torch.autograd.grad(ref, x, dy)[0],
                        ),
                    ):
                        self.assertLess(
                            ((u.float() - v.float()).norm() / v.float().norm()).item(),
                            1.0e-3 if dtype == torch.bfloat16 else 2.0e-6,
                        )


if __name__ == "__main__":
    unittest.main()

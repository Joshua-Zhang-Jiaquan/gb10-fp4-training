"""Exactness checks for ordered expert reduction and the compact LoRA epilogue."""

import unittest
from types import SimpleNamespace

import torch

from inkling_combine import OrderedCombine
from inkling_grouped import adapter_tiles, tiled_adapter
from inkling_rms import OrderedInverseRMS, OrderedRMS
from inkling_tile_epilogue import TiledProjection, tile_sources


class RouteTests(unittest.TestCase):
    def test_shared_normalization_input(self):
        torch.manual_seed(215)
        x = torch.randn(33, 2304, device="cuda", requires_grad=True)
        upstream = torch.randn_like(x)
        expected = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1.0e-6) + 0.7 * x
        actual = x * OrderedInverseRMS.apply(x, 1.0e-6) + 0.7 * x
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(
            torch.autograd.grad(actual, x, upstream)[0],
            torch.autograd.grad(expected, x, upstream)[0],
            rtol=0,
            atol=0,
        )

    def test_ordered_rms(self):
        torch.manual_seed(496)
        for rows, h in ((16, 128), (19, 256), (129, 2304), (2048, 2304)):
            for dtype in (torch.float32, torch.bfloat16):
                x = torch.randn(rows, h, device="cuda", dtype=dtype, requires_grad=True)
                for w in (None, torch.randn(h, device="cuda", dtype=torch.bfloat16)):
                    xf = x.float()
                    norm = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + 1.0e-6)
                    ref = (norm * w if w is not None else norm).to(dtype)
                    result = OrderedRMS.apply(x, w, 1.0e-6)
                    dy = torch.randn_like(result)
                    with self.subTest(
                        rows=rows, h=h, dtype=dtype, weighted=w is not None
                    ):
                        torch.testing.assert_close(result, ref, rtol=0, atol=0)
                        torch.testing.assert_close(
                            torch.autograd.grad(result, x, dy)[0],
                            torch.autograd.grad(ref, x, dy)[0],
                            rtol=0,
                            atol=0,
                        )

    def test_ordered_combine(self):
        torch.manual_seed(349)
        for n, h in ((2, 31), (129, 256), (512, 2304)):
            x = torch.randn(
                n * 8, h, device="cuda", dtype=torch.bfloat16, requires_grad=True
            )
            restore = torch.randperm(n * 8, device=x.device)
            for dtype in (torch.float32, torch.bfloat16):
                w = torch.randn(n, 8, device=x.device, dtype=dtype, requires_grad=True)
                ref = (
                    (x[restore].reshape(n, 8, h).float() * w.float().unsqueeze(-1))
                    .sum(1)
                    .to(dtype)
                )
                actual = OrderedCombine.apply(x, restore, w, dtype)
                dy = torch.randn(h, n, device=x.device, dtype=dtype).T
                for a, b in zip(
                    (ref, *torch.autograd.grad(ref, (x, w), dy)),
                    (actual, *torch.autograd.grad(actual, (x, w), dy)),
                    strict=True,
                ):
                    torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_tiled_projection(self):
        torch.manual_seed(863)

        def rand(*shape):
            return torch.randn(
                *shape, device="cuda", dtype=torch.bfloat16, requires_grad=True
            )

        counts = torch.tensor([0, 257, 1, 0, 47], device="cuda")
        groups = torch.arange(5, device="cuda").repeat_interleave(counts)
        layout = adapter_tiles(groups, counts.cumsum(0, dtype=torch.int32))
        x = rand(len(groups), 128)
        base = rand(len(groups), 272)[:, :256]
        a, b = rand(5, 16, 128), rand(5, 256, 16)
        layer = SimpleNamespace(a=a, b=b)
        trimmed = adapter_tiles(groups, counts.cumsum(0, dtype=torch.int32), trim=True)
        self.assertLess(trimmed[0].numel(), layout[0].numel())
        for factor, candidate_layout in ((2.0, layout), (0.7, layout), (2.0, trimmed)):
            actual = TiledProjection.apply(
                base,
                x,
                a,
                b,
                *candidate_layout,
                tile_sources(*candidate_layout),
                factor,
            )
            ref = base + factor * tiled_adapter(layer, x, layout, "compact")
            dy = torch.randn(256, len(groups), device="cuda", dtype=x.dtype).T
            params = (base, x, a, b)
            for i, j in zip(
                (ref, *torch.autograd.grad(ref, params, dy)),
                (actual, *torch.autograd.grad(actual, params, dy)),
                strict=True,
            ):
                torch.testing.assert_close(i, j, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()

"""Exactness checks for ordered expert reduction and the compact LoRA epilogue."""

import unittest
from types import SimpleNamespace

import torch

from inkling_combine import OrderedCombine
from inkling_grouped import adapter_tiles, tiled_adapter
from inkling_rms import OrderedApply, OrderedInverseRMS, OrderedRMS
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
                    split = OrderedApply.apply(
                        xf, OrderedInverseRMS.apply(xf, 1.0e-6, True), w, dtype
                    )
                    dy = torch.randn_like(result)
                    with self.subTest(
                        rows=rows, h=h, dtype=dtype, weighted=w is not None
                    ):
                        torch.testing.assert_close(result, ref, rtol=0, atol=0)
                        torch.testing.assert_close(split, ref, rtol=0, atol=0)
                        expected_dx = torch.autograd.grad(ref, x, dy)[0]
                        torch.testing.assert_close(
                            torch.autograd.grad(split, x, dy)[0],
                            expected_dx,
                            rtol=0,
                            atol=0,
                        )
                        torch.testing.assert_close(
                            torch.autograd.grad(result, x, dy)[0],
                            expected_dx,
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
                dy = torch.randn(h, n, device=x.device, dtype=dtype).T
                expected = ref, *torch.autograd.grad(ref, (x, w), dy)
                for direct in (False, True):
                    actual = OrderedCombine.apply(x, restore, w, dtype, direct)
                    for a, b in zip(
                        expected,
                        (actual, *torch.autograd.grad(actual, (x, w), dy)),
                        strict=True,
                    ):
                        torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_gather_input(self):
        from inkling_combine import GatherInput

        self.addCleanup(
            torch.use_deterministic_algorithms,
            torch.are_deterministic_algorithms_enabled(),
        )
        torch.use_deterministic_algorithms(True)
        torch.manual_seed(245)
        for dtype in (torch.bfloat16, torch.float32):
            for tokens, width in ((1, 64), (16, 127), (273, 2304)):
                order = torch.randperm(tokens * 8, device="cuda")
                restore = order.argsort()
                x = torch.randn(tokens, width + 1, device="cuda", dtype=dtype)[
                    :, :width
                ].requires_grad_()
                actual = GatherInput.apply(x, order, restore)
                expected = x.index_select(0, order // 8).bfloat16()
                dy = torch.randn_like(actual)
                with self.subTest(dtype=dtype, tokens=tokens):
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    torch.testing.assert_close(
                        torch.autograd.grad(actual, x, dy)[0],
                        torch.autograd.grad(expected, x, dy)[0],
                        rtol=0,
                        atol=0,
                    )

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
        for factor, candidate_layout, direct in (
            (2.0, layout, False),
            (0.7, layout, False),
            (2.0, trimmed, False),
            (0.7, trimmed, "direct"),
            (2.0, trimmed, "tile-sum"),
            (2.0, trimmed, "serial"),
            (2.0, trimmed, "pointer"),
            (0.7, trimmed, "pointer-grad"),
            (0.7, trimmed, "pointer-meta"),
        ):
            actual = TiledProjection.apply(
                base,
                x,
                a,
                b,
                *candidate_layout,
                tile_sources(*candidate_layout),
                factor,
                direct,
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

    def test_ordered_weight_gradient(self):
        from inkling_pointer import ordered_gradient, pointer_layout, weight_gradient

        torch.manual_seed(367)
        counts = torch.tensor([0, 1, 127, 128, 129, 512, 0], device="cuda")
        ends = counts.cumsum(0, dtype=torch.int32)
        rows = int(ends[-1])
        owners, _, tile, source, bounds = pointer_layout(ends, rows)
        for width in (72, 1152, 2304):
            wide = torch.randn(rows, width, device="cuda", dtype=torch.bfloat16)
            narrow = torch.randn(
                owners.numel(), tile, 16, device="cuda", dtype=torch.bfloat16
            )
            narrow.masked_fill_(source.view(-1, tile, 1) < 0, 0)
            wide[0, 0] = float("nan")
            for tr in (False, True):
                expected = weight_gradient(
                    wide, narrow, owners, source, bounds, tr, fused_pointers=True
                )
                got = ordered_gradient(wide, narrow, ends, bounds, tr)
                torch.testing.assert_close(
                    got, expected, rtol=0, atol=0, equal_nan=True
                )
                self.assertTrue(torch.isfinite(got[2:]).all())

    def test_pointer_layout(self):
        from inkling_pointer import pointer_layout

        for counts in ([0], [127], [0, 257, 0, 128, 47, 0], [2, 0, 0, 0]):
            ends = torch.tensor(counts, device="cuda", dtype=torch.int32).cumsum(
                0, dtype=torch.int32
            )
            groups = torch.arange(len(counts), device="cuda").repeat_interleave(
                torch.tensor(counts, device="cuda")
            )
            owners, slots, tile = adapter_tiles(groups, ends, trim=True)
            expected_bounds = torch.searchsorted(
                owners, torch.arange(len(counts) + 1, device="cuda"), out_int32=True
            )
            fixed = pointer_layout(ends, groups.numel(), fixed_capacity=True)
            padded = owners.numel() * tile
            torch.testing.assert_close(
                fixed[0][: owners.numel()], owners, rtol=0, atol=0
            )
            torch.testing.assert_close(fixed[1], slots, rtol=0, atol=0)
            torch.testing.assert_close(
                fixed[3][:padded], tile_sources(owners, slots, tile), rtol=0, atol=0
            )
            self.assertTrue((fixed[3][padded:] == -1).all())
            torch.testing.assert_close(fixed[4], expected_bounds, rtol=0, atol=0)
            got = pointer_layout(ends, groups.numel())
            for a, b in zip(
                (got[0], got[1], got[3], got[4]),
                (owners, slots, tile_sources(owners, slots, tile), expected_bounds),
                strict=True,
            ):
                torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_pointer_gradient_isolates_partial_experts(self):
        from inkling_pointer import weight_gradient
        from inkling_tile_epilogue import pad_active_rows, tile_gradient

        torch.manual_seed(98)
        counts = torch.tensor([0, 129, 1, 128], device="cuda")
        groups = torch.arange(len(counts), device="cuda").repeat_interleave(counts)
        owners, slots, tile = adapter_tiles(
            groups, counts.cumsum(0, dtype=torch.int32), trim=True
        )
        source = tile_sources(owners, slots, tile)
        bounds = torch.searchsorted(
            owners, torch.arange(5, device="cuda"), out_int32=True
        )
        rows = torch.randn(len(groups), 128, device="cuda", dtype=torch.bfloat16)
        rows[129, 0] = float("nan")
        narrow = pad_active_rows(torch.randn_like(rows[:, :16]), source, tile)
        wide = pad_active_rows(rows, source, tile)
        for transpose in (False, True):
            lhs, rhs = (narrow.mT, wide) if transpose else (wide.mT, narrow)
            expected = tile_gradient(
                torch.bmm(lhs, rhs, out_dtype=torch.float32), bounds
            )
            for fused in (False, True):
                actual = weight_gradient(
                    rows,
                    narrow,
                    owners,
                    source,
                    bounds,
                    transpose,
                    fused_pointers=fused,
                )
                torch.testing.assert_close(
                    actual, expected, rtol=0, atol=0, equal_nan=True
                )
                self.assertTrue(torch.isfinite(actual[1]).all())


if __name__ == "__main__":
    unittest.main()

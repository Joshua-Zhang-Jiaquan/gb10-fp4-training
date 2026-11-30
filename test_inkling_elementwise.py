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
    def test_topk_weight_gather(self):
        from inkling_router_gather import TopKWeightGather

        for width in (8, 19, 128):
            scores = torch.randn(21, width, device="cuda", requires_grad=True)
            ids = scores.topk(8, sorted=False).indices
            grad = torch.randn(8, 21, device="cuda").T
            reference = scores.gather(1, ids)
            actual = TopKWeightGather.apply(scores, ids)
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)
            torch.testing.assert_close(
                torch.autograd.grad(actual, scores, grad)[0],
                torch.autograd.grad(reference, scores, grad)[0],
                rtol=0,
                atol=0,
            )

    def test_dynamic_taps(self):
        from inkling_dynamic_conv import DynamicTaps
        from inkling_dynamic_conv_probe import reference

        torch.manual_seed(212)
        for time, heads, width in ((1, 2, 6), (23, 3, 21), (512, 8, 1024)):
            x = torch.randn(
                2, time, width, device="cuda", dtype=torch.bfloat16
            ).requires_grad_()
            d = torch.randn(
                2, time, heads, 4, device="cuda", dtype=torch.bfloat16
            ).requires_grad_()
            w = torch.randn(4, width, device="cuda", dtype=torch.bfloat16).float()
            dy = torch.randn(2, width, time, device="cuda", dtype=x.dtype).transpose(
                1, 2
            )
            ref = reference(x, w, d.float())
            actual = DynamicTaps.apply(x, w, d.float())
            torch.testing.assert_close(actual, ref, rtol=0, atol=0)
            for one, other in zip(
                torch.autograd.grad(actual, (x, d), dy),
                torch.autograd.grad(ref, (x, d), dy),
                strict=True,
            ):
                torch.testing.assert_close(one, other, rtol=0, atol=0)

    def test_packed_gather(self):
        from inkling_combine import GatherInput
        from inkling_weights import token_operands

        torch.manual_seed(1298)
        order = torch.randperm(19 * 8, device="cuda")
        restore = order.argsort()
        for dtype in (torch.float32, torch.bfloat16):
            x = torch.randn(19, 240, device="cuda", dtype=dtype)[
                :, ::1
            ].requires_grad_()
            expected = GatherInput.apply(x, order, restore)
            actual, q, s, g = GatherInput.apply(x, order, restore, True)
            (rq, rs, _), rg = token_operands(expected.detach()[None])
            for a, b in ((actual, expected), (q, rq), (s, rs), (g, rg)):
                torch.testing.assert_close(a, b, atol=0, rtol=0)
            dy = torch.randn_like(expected)
            torch.testing.assert_close(
                torch.autograd.grad(actual, x, dy)[0],
                torch.autograd.grad(expected, x, dy)[0],
                atol=0,
                rtol=0,
            )

    def test_attention_output_gate(self):
        from inkling_output_gate import AttentionOutputGate

        torch.manual_seed(763)
        for width in (7, 1152, 2304):
            x, logits = [
                torch.randn(
                    (2, 19, width), device="cuda", dtype=torch.bfloat16
                ).requires_grad_()
                for _ in range(2)
            ]
            dy = torch.randn(2, width, 19, device="cuda", dtype=x.dtype).transpose(1, 2)
            ref = (x.float() * logits.float().sigmoid()).to(x.dtype)
            result = AttentionOutputGate.apply(x, logits)
            torch.testing.assert_close(result, ref, rtol=0, atol=0)
            expected = torch.autograd.grad(ref, (x, logits), dy)
            actual = torch.autograd.grad(result, (x, logits), dy)
            for one, other in zip(actual, expected, strict=True):
                torch.testing.assert_close(one, other, rtol=0, atol=0)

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

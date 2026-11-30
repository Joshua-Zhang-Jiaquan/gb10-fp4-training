"""SM121 CUDA regression for active expert rows, including empty and hot experts."""

import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from inkling_combine import Combine
from inkling_grouped import CappedSwiGLU, adapter_tiles, projection, weight_scales
from inkling_train import checkpoint_trace_contexts, chunked_training_loss
from inkling_weights import InklingProjection, RowMaster
from native import current_trace, summarize_trace, trace_launches


class GroupedTest(unittest.TestCase):
    @unittest.skipUnless(
        (Path(__file__).parent / "build/libinkling_grouped-row-gain.so").is_file(),
        "optional row-gain kernel was not built",
    )
    def test_grouped_row_gain(self):
        from inkling_grouped import product

        torch.manual_seed(192)
        counts = [0, 1, 127, 0, 129, 3, 0]
        ends = torch.tensor(counts, device="cuda").cumsum(0, dtype=torch.int32)
        master = RowMaster.from_float(
            torch.randn(len(counts), 256, 384, device="cuda", dtype=torch.bfloat16)
        )
        for transpose, width in ((False, 384), (True, 256)):
            x = torch.randn(sum(counts), width, device="cuda", dtype=torch.bfloat16)
            x *= torch.linspace(0, 13, len(x), device="cuda")[:, None]
            for direct in ("0", "1"):
                with patch.dict(
                    os.environ,
                    INKLING_DIRECT_SCALES=direct,
                    INKLING_GROUPED_KERNEL="cooperative",
                ):
                    reference = product(x, ends, master, transpose)
                    os.environ["INKLING_GROUPED_KERNEL"] = "row-gain"
                    torch.testing.assert_close(
                        product(x, ends, master, transpose), reference, atol=0, rtol=0
                    )

    def test_register_pack(self):
        import inkling_weights as weights

        torch.manual_seed(619)
        for k in (16, 496, 512, 768, 1152, 2304, 4096, 4112):
            base = torch.randn(3 * 9 * k + 1, dtype=torch.bfloat16, device="cuda")
            for offset in (0, 1):
                x = base[offset : offset + 3 * 9 * k].view(3, 9, k)
                x[0, 0].zero_()
                x[1, 0] *= 1.0e-21
                with patch.object(weights, "USE_REGISTER_PACK", False):
                    (q, s, _), g = weights.token_operands(x)
                with patch.object(weights, "USE_REGISTER_PACK", True):
                    (cq, cs, _), cg = weights.token_operands(x)
                for a, b in ((q, cq), (s, cs), (g, cg)):
                    torch.testing.assert_close(a, b, atol=0, rtol=0)

    def test_direct_scale_layout(self):
        from inkling_scale_probe import compare

        torch.manual_seed(191)
        for counts, width in (([0, 1, 0, 127, 129, 0], 192), ([0, 257, 0], 256)):
            ends = torch.tensor(counts, device="cuda").cumsum(0, dtype=torch.int32)
            x = torch.randn(sum(counts), width + 4, device="cuda")[:, :width]
            x[0] = 0
            compare(x, ends, 384)

    def test_adapter_tiles(self):
        for counts in ([0, 1, 0, 127], [129, 0, 257, 0], [0, 512], [1, 1, 1]):
            counts = torch.tensor(counts)
            groups = torch.arange(len(counts)).repeat_interleave(counts)
            ends = counts.cumsum(0, dtype=torch.int32)
            owners, slots, tile = adapter_tiles(groups, ends)
            self.assertTrue(torch.equal(owners[slots // tile], groups))
            self.assertEqual(slots.unique().numel(), groups.numel())
            self.assertTrue(torch.all(slots >= 0))
            self.assertTrue(torch.all(slots < owners.numel() * tile))

    def test_trace_counts_active_rows_once(self):
        events = [
            {"kernel": "padded", "m": 5, "experts": 2, "k": 16, "n": 12, "ms": 2.0},
            {
                "kernel": "active",
                "assignments": 7,
                "experts": 2,
                "k": 16,
                "n": 12,
                "ms": 1.0,
            },
        ]
        summary = summarize_trace(events)
        self.assertEqual(summary["padded"]["submitted_flops"], 2 * 10 * 16 * 12)
        self.assertEqual(summary["active"]["submitted_flops"], 2 * 7 * 16 * 12)

    def test_checkpoint_trace_across_backward(self):
        def block(x):
            current_trace().append("block")
            return x.sin().cos()

        x = torch.tensor(1.25, requires_grad=True)
        with trace_launches() as calls:
            y = torch.utils.checkpoint.checkpoint(
                block, x, use_reentrant=False, context_fn=checkpoint_trace_contexts
            )
        y.backward()
        self.assertEqual(calls, ["block", "block"])

    def test_weighted_route(self):
        torch.manual_seed(623)
        v = torch.randn(
            113 * 8, 2304, device="cuda", dtype=torch.bfloat16, requires_grad=True
        )
        w = torch.randn(113, 8, device="cuda", requires_grad=True)
        order = torch.randperm(len(v), device=v.device)
        ref = (v[order].reshape(113, 8, -1).float() * w.unsqueeze(-1)).sum(1).bfloat16()
        val = Combine.apply(v, order, w, ref.dtype)
        dy = torch.randn_like(ref)
        for a, b in zip(
            (val, *torch.autograd.grad(val, (v, w), dy)),
            (ref, *torch.autograd.grad(ref, (v, w), dy)),
            strict=True,
        ):
            self.assertLess(
                ((a.float() - b.float()).norm() / b.float().norm()).item(), 0.0005
            )

    def test_fused_head_loss(self):
        from inkling_head_loss import CompactSoftcappedLoss, SoftcappedLoss

        torch.manual_seed(599)
        for width in (257, 200058):
            for dtype in (torch.float32, torch.bfloat16):
                logits = (torch.randn(9, width + 6, dtype=dtype, device="cuda") * 8)[
                    :, :width
                ].requires_grad_()
                labels = torch.randint(width, (9,), device="cuda")
                labels[0] = -100
                scale = 30.0
                ref = torch.nn.functional.cross_entropy(
                    (logits.float() / scale).tanh() * scale, labels, reduction="sum"
                )
                for loss_fn in (
                    (SoftcappedLoss, CompactSoftcappedLoss)
                    if dtype == torch.bfloat16
                    else (SoftcappedLoss,)
                ):
                    got = loss_fn.apply(logits, labels, scale)
                    for gain in (0.00048828125, 0.7):
                        dy = torch.tensor(gain, device="cuda")
                        actual = torch.autograd.grad(
                            got, logits, dy, retain_graph=True
                        )[0]
                        expected = torch.autograd.grad(
                            ref, logits, dy, retain_graph=True
                        )[0]
                        with self.subTest(
                            implementation=loss_fn.__name__,
                            width=width,
                            dtype=dtype,
                            gain=gain,
                        ):
                            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    torch.testing.assert_close(got, ref, rtol=0, atol=0)

    def test_compact_head_across_streams(self):
        from inkling_head_loss import CompactSoftcappedLoss, head_table

        logits = torch.randn(
            8, 257, device="cuda", dtype=torch.bfloat16, requires_grad=True
        )
        labels = torch.arange(8, device="cuda")
        cap = 31.0
        main = torch.cuda.current_stream()
        producer = torch.cuda.Stream()
        with torch.cuda.stream(producer):
            head_table(logits.device, cap)
        actual = CompactSoftcappedLoss.apply(logits, labels, cap)
        expected = torch.nn.functional.cross_entropy(
            (logits.float() / cap).tanh() * cap, labels, reduction="sum"
        )
        for a, b in zip(
            (actual, *torch.autograd.grad(actual, logits)),
            (expected, *torch.autograd.grad(expected, logits)),
            strict=True,
        ):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        main.synchronize()

    def test_routed_token_pack(self):
        from inkling_weights import token_operands

        torch.manual_seed(639)
        for n, k in ((1, 64), (19, 128), (73, 2304)):
            x = torch.randn(1, n, k, device="cuda", dtype=torch.bfloat16)
            order = torch.randperm(n * 8, device="cuda")
            restore = torch.argsort(order)
            a, g = token_operands(x, restore=restore)
            b, h = token_operands(x[:, order // 8])
            for actual, expected in zip((*a, g), (*b, h), strict=True):
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    def test_chunked_loss(self):
        torch.manual_seed(182)
        emb = torch.nn.Embedding(31, 16, device="cuda")
        head = torch.nn.Linear(16, 31, device="cuda")

        def backbone(input_ids, use_cache):
            return SimpleNamespace(last_hidden_state=emb(input_ids))

        model = SimpleNamespace(model=backbone, lm_head=head, logit_softcap=torch.tanh)
        tokens = torch.randint(31, (2, 7), device="cuda")
        labels = torch.randint(31, (14,), device="cuda")
        ref = torch.nn.functional.cross_entropy(
            torch.tanh(head(emb(tokens))).reshape(14, 31), labels
        )
        val = chunked_training_loss(model, tokens, labels, 3)
        params = (emb.weight, head.weight, head.bias)
        torch.testing.assert_close(val, ref)
        for a, b in zip(
            torch.autograd.grad(val, params),
            torch.autograd.grad(ref, params),
            strict=True,
        ):
            torch.testing.assert_close(a, b)

    def test_projections(self):
        torch.manual_seed(182)
        for counts, n, k in (([0, 7, 0, 19], 128, 128), ([9, 0, 19, 130], 384, 256)):
            master = RowMaster.from_float(
                torch.randn(len(counts), n, k, device="cuda", dtype=torch.bfloat16)
                * 0.02
            )
            layer = InklingProjection(master, n, 16, 32)
            with torch.no_grad():
                layer.b.normal_(0, 0.003)
            x = torch.randn(
                sum(counts), k, device="cuda", dtype=torch.bfloat16, requires_grad=True
            )
            ends = torch.tensor(counts, device="cuda").cumsum(0, dtype=torch.int32)
            capacity = max(counts)
            slots = torch.cat(
                [
                    i * capacity + torch.arange(c, device=x.device)
                    for i, c in enumerate(counts)
                ]
            )
            padded = x.new_zeros(len(counts) * capacity, k).index_copy(0, slots, x)
            ref = layer(padded.reshape(len(counts), capacity, k)).flatten(0, 1)[slots]
            dy = torch.randn_like(ref)
            params = (x, layer.a, layer.b)
            grads = torch.autograd.grad(ref, params, dy)
            sorted_groups = torch.arange(
                len(counts), device=x.device
            ).repeat_interleave(torch.tensor(counts, device=x.device))
            tiles = adapter_tiles(sorted_groups, ends)
            for segmented, layout, fp32_grad in (
                (False, None, False),
                (True, None, False),
                (False, tiles, False),
                (False, tiles, True),
            ):
                with trace_launches() as trace:
                    val = projection(layer, x, ends, segmented, layout, fp32_grad)
                actual = torch.autograd.grad(val, params, dy)
                self.assertEqual([v["transpose"] for _, _, v in trace], [False, True])
                for a, b in zip((val, *actual), (ref, *grads), strict=True):
                    error = (a.float() - b.float()).norm() / b.float().norm().clamp_min(
                        1e-20
                    )
                    self.assertLess(
                        error.item(),
                        0.006 if layout is not None and not fp32_grad else 0.003,
                    )
                self.assertTrue(
                    torch.equal(
                        actual[-1][counts.index(0)], torch.zeros_like(actual[-1][0])
                    )
                )

    def test_joint_input_gradient(self):
        from inkling_pointer import pointer_layout

        torch.manual_seed(181)
        counts = [0, 7, 130, 0, 19]
        ends = torch.tensor(counts, device="cuda").cumsum(0, dtype=torch.int32)
        rows = sum(counts)
        master = RowMaster.from_float(
            torch.randn(len(counts), 256, 384, device="cuda") * 0.02
        )
        layer = InklingProjection(master, 256, rank=16)
        with torch.no_grad():
            layer.b.normal_(0, 0.003)
        x = torch.randn(
            rows, 384, device="cuda", dtype=torch.bfloat16, requires_grad=True
        )
        dy = torch.randn(rows, 256, device="cuda", dtype=torch.bfloat16)
        layout = (*pointer_layout(ends, rows, fixed_capacity=True), ends)

        def run(mode):
            with (
                patch.dict(os.environ, {"INKLING_JOIN_EXPERT_DX": mode}),
                trace_launches() as trace,
            ):
                value = projection(
                    layer, x, ends, layout=layout, fp32_grad="ordered-grad"
                )
                grads = torch.autograd.grad(value, (x, layer.a, layer.b), dy)
            self.assertEqual(
                [event["transpose"] for _, _, event in trace], [False, True]
            )
            self.assertTrue(all(torch.count_nonzero(g[[0, 3]]) == 0 for g in grads[1:]))
            return value, *grads

        baseline = run("0")
        for mode in ("1", "stream", "both", "reuse"):
            with self.subTest(mode=mode):
                for actual, expected in zip(run(mode), baseline, strict=True):
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    @unittest.skipUnless(
        os.getenv("NVFP4_BACKEND") in ("hybrid", "cutlass"), "requires CUTLASS"
    )
    def test_prepared_dense_scales(self):
        from cutlass_backend import _prepared
        from inkling_weights import TokenProduct

        if _prepared is None:
            self.skipTest("optional prepared CUTLASS entry point unavailable")
        torch.manual_seed(191)
        master = RowMaster.from_float(torch.randn(1, 192, 256, device="cuda") * 0.02)
        x = torch.randn(1, 1024, 256, device="cuda", dtype=torch.bfloat16)
        side = torch.cuda.Stream()
        parent = torch.cuda.current_stream()
        for mutate in (False, True):
            if mutate:
                master.scales[:, :32].zero_()
            with patch.dict(os.environ, {"INKLING_DENSE_SCALES": "0"}):
                expected = TokenProduct.product(x, master, False)
            with patch.dict(os.environ, {"INKLING_DENSE_SCALES": "1"}):
                actual = TokenProduct.product(x, master, False)
                side.wait_stream(parent)
                with torch.cuda.stream(side):
                    repeated = TokenProduct.product(x, master, False)
                parent.wait_stream(side)
            for item in (actual, repeated):
                torch.testing.assert_close(item, expected, atol=0, rtol=0)

    def test_layout_invalidation(self):
        master = SimpleNamespace()
        stream = torch.cuda.current_stream()
        scales = torch.zeros(2, 64, 8, device="cuda", dtype=torch.uint8)
        first = weight_scales(master, scales, False, stream)
        self.assertIs(first, weight_scales(master, scales, False, stream))
        scales.fill_(2)
        self.assertIsNot(first, weight_scales(master, scales, False, stream))

    def test_activation(self):
        torch.manual_seed(27)
        x = (
            torch.randn(31, 256, device="cuda", dtype=torch.bfloat16) * 8
        ).requires_grad_()
        g, u = x.float().chunk(2, -1)
        ref = (
            (torch.tanh(g / 10) * 10) * torch.sigmoid(g) * (torch.tanh(u / 8) * 8)
        ).bfloat16()
        val = CappedSwiGLU.apply(x, 10.0, 8.0)
        dy = torch.randn_like(ref)
        for a, b in (
            (val, ref),
            (torch.autograd.grad(val, x, dy)[0], torch.autograd.grad(ref, x, dy)[0]),
        ):
            self.assertLess(
                ((a.float() - b.float()).norm() / b.float().norm()).item(), 0.0002
            )


if __name__ == "__main__":
    unittest.main()

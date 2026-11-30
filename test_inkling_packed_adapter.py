import unittest

import torch
from torch import nn

from inkling_packed_adapter import PackedAdamW, PackedAdapters, PackedFactor
from inkling_weights import InklingProjection, RowMaster
from weights import decode


class PackedFactorTests(unittest.TestCase):
    def test_rounding_and_replay(self):
        row = torch.tensor(
            [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.5, -1, -1.5, -2, -3, -4, -6, 2.5],
            device="cuda",
            dtype=torch.bfloat16,
        )
        value = row.repeat(1, 4096, 1)
        p = PackedFactor(value, 1234)
        actual = p.decode()
        torch.testing.assert_close(
            actual, decode(*p.values()).bfloat16(), rtol=0, atol=0
        )
        torch.testing.assert_close(actual[:, :, :15], value[:, :, :15], rtol=0, atol=0)
        self.assertLess(abs(actual[:, :, 15].float().mean().item() - 2.5), 0.05)
        step = torch.tensor(12, device="cuda")
        p.encode(value, step, False)
        before = p.codes.clone()
        p.encode(value, step, False)
        self.assertTrue(torch.equal(before, p.codes))
        p.encode(value, step + 1, False)
        self.assertFalse(torch.equal(before, p.codes))
        p.encode(torch.zeros_like(value), step, False)
        self.assertEqual(int(torch.count_nonzero(p.decode())), 0)

    def test_missing_and_zero_gradient(self):
        torch.manual_seed(1)
        layer = InklingProjection(
            RowMaster.from_float(torch.randn(2, 64, 64, device="cuda")), 64, 16, 32
        )
        model = nn.Sequential(layer)
        packed = PackedAdapters(model, 42, 1)
        opt = PackedAdamW(packed, 0.01, False)
        self.assertEqual(list(model.parameters()), [])
        self.assertEqual(layer.packed_b.codes.count_nonzero().item(), 0)
        with packed.materialize(True):
            (layer.a[0].float().sum() + layer.b[0].float().sum()).backward()
            opt.step()
        old = {k: v.clone() for k, v in packed.tensors()["0.b"].items()}
        with packed.materialize(True):
            (layer.a * 0).sum().backward()
            opt.step()
        self.assertTrue(
            all(torch.equal(old[k], v) for k, v in packed.tensors()["0.b"].items())
        )
        self.assertEqual(opt.moments["0.b"]["step"].item(), 1)
        self.assertEqual(opt.moments["0.a"]["step"].item(), 2)
        self.assertNotIn("a", vars(layer))
        self.assertNotIn("b", vars(layer))
        self.assertFalse(opt.impl.state)
        self.assertFalse(opt.impl.param_groups[0]["params"])
        self.assertEqual(layer.packed_b.decode()[1].count_nonzero().item(), 0)

    def test_inactive_expert_momentum_matches_adamw(self):
        torch.manual_seed(23)
        layer = InklingProjection(
            RowMaster.from_float(torch.randn(2, 64, 64, device="cuda")), 64, 16, 32
        )
        packed = PackedAdapters(nn.Sequential(layer), 179, 1)
        optimizer = PackedAdamW(packed, 0.01, False)
        leaf = nn.Parameter(layer.packed_a.decode())
        reference = torch.optim.AdamW([leaf], lr=0.01, fused=True)
        expected = []
        optimizer.audit = lambda name, factor, value, it: expected.append(value.clone())
        for active in (0, 1, 1, 0):
            with torch.no_grad():
                leaf.copy_(layer.packed_a.decode())
            grad = torch.zeros_like(leaf)
            grad[active].fill_(0.25)
            leaf.grad = grad
            reference.step()
            with packed.materialize(True):
                layer.a.grad = grad
                optimizer.step()
            self.assertEqual(len(expected), 1)
            self.assertTrue(torch.equal(expected.pop(), leaf))
            for key, value in reference.state[leaf].items():
                self.assertTrue(torch.equal(value, optimizer.moments["0.a"][key]))
        self.assertNotIn("0.b", optimizer.moments)

    def test_routed_gradients_with_shared_packed_factors(self):
        from inkling_grouped import projection
        from inkling_pointer import pointer_layout

        torch.manual_seed(212)
        counts = [0, 7, 130, 0, 19]
        rows = sum(counts)
        master = RowMaster.from_float(torch.randn(5, 256, 384, device="cuda") * 0.02)
        layer = InklingProjection(master, 256, 16, 32)
        with torch.no_grad():
            layer.b.normal_(0, 0.02)
        packed = PackedAdapters(nn.Sequential(layer), 17, 1)
        ends = torch.tensor(counts, device="cuda").cumsum(0, dtype=torch.int32)
        layout = (*pointer_layout(ends, rows, fixed_capacity=True), ends)
        x = torch.randn(
            rows, 384, device="cuda", dtype=torch.bfloat16, requires_grad=True
        )
        dy = torch.randn(rows, 256, device="cuda", dtype=x.dtype)

        def evaluate(mult):
            y = projection(
                layer, x * mult, ends, layout=layout, fp32_grad="ordered-grad"
            )
            return y

        with packed.materialize(True):
            values = [evaluate(mult) for mult in (1.0, 0.5, -0.25)]
            params = (x, layer.a, layer.b)
            pieces = [
                torch.autograd.grad(y, params, dy, retain_graph=True) for y in values
            ]
            grads = torch.autograd.grad(values, params, (dy, dy, dy))
            for j, g in enumerate(grads):
                torch.testing.assert_close(
                    g.float(),
                    sum(part[j].float() for part in pieces),
                    rtol=0.02,
                    atol=0.01,
                )
        packed.direct = {"0.a", "0.b"}
        with packed.materialize(True):
            self.assertEqual(layer.a.untyped_storage().nbytes(), 2)
            out = [evaluate(mult) for mult in (1.0, 0.5, -0.25)]
            direct = torch.autograd.grad(out, (x, layer.a, layer.b), (dy, dy, dy))
            for a, b in zip((*out, *direct), (*values, *grads), strict=True):
                rel = (a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-20)
                self.assertLess(rel.item(), 0.01)
            for g in direct[1:]:
                self.assertEqual(g[[0, 3]].count_nonzero().item(), 0)

    def test_graph_reads_current_packed_bytes_and_rng_step(self):
        import copy

        torch.manual_seed(41)
        v = torch.randn(3, 7, 48, device="cuda", dtype=torch.bfloat16)
        candidate = PackedFactor(v, 41)
        reference = copy.deepcopy(candidate)
        s = torch.zeros((), device="cuda", dtype=torch.int64)
        t = torch.zeros_like(s)

        def update(p, step):
            step.add_(1)
            p.encode(p.decode() + 0.02, step, True)

        update(reference, t)
        update(candidate, s)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            update(candidate, s)
        for i in range(2):
            if i:
                reference.codes[1, 0, 0] = 33
                candidate.codes[1, 0, 0] = 33
            update(reference, t)
            graph.replay()
            for left, right in zip(reference.values(), candidate.values(), strict=True):
                self.assertTrue(torch.equal(left, right))
            self.assertTrue(torch.equal(s, t))

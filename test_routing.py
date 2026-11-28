"""Check dispatch, weighted combination and gradients against per-expert PyTorch."""

import torch
import torch.nn.functional as F
from torch import nn
from granite import Experts


def main():
    torch.manual_seed(17)
    old = nn.Module()
    old.num_experts = 8
    old.act_fn = F.silu
    old.gate_up_proj = nn.Parameter(
        torch.randn(8, 128, 128, device="cuda", dtype=torch.bfloat16) * 0.06
    )
    old.down_proj = nn.Parameter(
        torch.randn(8, 128, 64, device="cuda", dtype=torch.bfloat16) * 0.09
    )
    layer = Experts(old, packed=False)
    x = torch.randn(23, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    # Skew, unused experts, and distinct positions for the same expert.
    idx = torch.stack(
        (torch.arange(23, device="cuda") % 4, torch.full((23,), 5, device="cuda")),
        dim=1,
    )
    w = (
        torch.randn(23, 2, device="cuda")
        .softmax(-1)
        .to(torch.bfloat16)
        .requires_grad_()
    )
    out = layer(x, idx, w)
    assert torch.equal(out, layer(x, idx, w))
    ref = []
    for slot in range(2):
        rows = []
        for j, expert in enumerate(idx[:, slot].tolist()):
            gate, up = F.linear(x[j : j + 1], old.gate_up_proj[expert]).chunk(2, -1)
            rows.append(F.linear(F.silu(gate) * up, old.down_proj[expert]))
        ref.append(torch.cat(rows) * w[:, slot, None])
    expected = torch.stack(ref, dim=1).sum(1)
    dy = torch.randn_like(out)
    lhs = torch.autograd.grad(out, (x, w), dy)
    rhs = torch.autograd.grad(expected, (x, w), dy)
    for label, a, b in zip(
        ("output", "input_grad", "router_grad"), (out, *lhs), (expected, *rhs)
    ):
        error = (a.float() - b.float()).norm() / b.float().norm()
        print(label, error.item())
        assert error < 0.02


if __name__ == "__main__":
    main()

import json

import torch
from native import gemm
from weights import activation, decode, weight_gradient


def random_packed(e, m, k):
    data = torch.randint(256, (e, m, k // 2), device="cuda", dtype=torch.uint8)
    scales = (torch.rand(e, m, k // 16, device="cuda") * 2).to(torch.float8_e4m3fn)
    global_scales = torch.rand(e, device="cuda")
    levels = torch.tensor(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6], device="cuda"
    )
    codes = torch.stack((data & 15, data >> 4), dim=-1).flatten(-2)
    decoded = (
        levels[codes.long()]
        * scales.float().repeat_interleave(16, -1)
        * global_scales[:, None, None]
    )
    return (data, scales.view(torch.uint8), global_scales), decoded


def main():
    torch.manual_seed(71)
    torch.backends.cuda.matmul.allow_tf32 = False
    for role, e, m, n, k in [
        ("fprop", 2, 103, 512, 1536),
        ("dgrad", 2, 103, 1536, 512),
        ("wgrad", 2, 512, 1536, 128),
        ("tail", 1, 1, 40, 64),
        ("empty", 1, 0, 8, 64),
    ]:
        a, x = random_packed(e, m, k)
        b, w = random_packed(e, n, k)
        actual = gemm(a, b)
        expected = x @ w.transpose(1, 2)
        rel = ((actual.float() - expected).norm() / expected.norm()).item() if m else 0
        print(
            json.dumps(dict(role=role, e=e, m=m, n=n, k=k, relative_l2=rel)), flush=True
        )
        assert rel < 0.003

    x = torch.randn(2, 103, 1536, device="cuda", dtype=torch.bfloat16)
    dy = torch.randn(2, 103, 512, device="cuda", dtype=torch.bfloat16)
    actual = weight_gradient(x, dy)

    # Independent reference uses one contraction over the token axis for each
    # expert and explicitly drops the 25 padded zero-token columns.
    def decoded_operand(t):
        packed = activation(torch.nn.functional.pad(t.transpose(1, 2), (0, 25)))
        return decode(*packed)[:, :, :103]

    ref = torch.einsum("eot,eit->eoi", decoded_operand(dy), decoded_operand(x))
    err = ((actual.float() - ref).norm() / ref.norm()).item()
    print(json.dumps(dict(role="dW_from_routed_activations", relative_l2=err)))
    assert err < 0.003
    assert weight_gradient(x[:, :0], dy[:, :0]).count_nonzero().item() == 0


if __name__ == "__main__":
    main()

"""CUDA-event timings for dense and expert-shaped packed GEMMs (packing excluded)."""

import json
import statistics

import torch
from native import gemm
from weights import activation


def benchmark():
    torch.manual_seed(71)
    for e, m, n, k in [
        (1, 2048, 2048, 2048),
        (1, 512, 1536, 1536),
        (40, 103, 1024, 1536),
        (40, 410, 1536, 512),
        (1, 512, 49152, 1536),
    ]:
        x = torch.randn(e, m, k, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(e, n, k, device="cuda", dtype=torch.bfloat16)
        a, b = activation(x), activation(w)
        for kind, fn in [
            ("nvfp4", lambda: gemm(a, b)),
            ("bf16", lambda: torch.bmm(x, w.transpose(1, 2))),
        ]:
            for _ in range(5):
                fn()
            times = []
            for _ in range(5):
                start, end = (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
                start.record()
                for _ in range(20):
                    fn()
                end.record()
                end.synchronize()
                times.append(start.elapsed_time(end) / 20)
            ms = statistics.median(times)
            print(
                json.dumps(
                    dict(
                        backend=kind,
                        experts=e,
                        m=m,
                        n=n,
                        k=k,
                        ms=ms,
                        tflops=2 * e * m * n * k / (ms * 1e9),
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    benchmark()

"""Optional CUTLASS 4.3.5 TMA backend for the same packed GEMM contract."""

import ctypes
from pathlib import Path

_library = ctypes.CDLL(str(Path(__file__).parent / "build/libcutlass_fp4.so"))
_product = _library.cutlass_product
_product.argtypes = (
    [ctypes.c_void_p] * 9 + [ctypes.c_size_t] + [ctypes.c_int] * 4 + [ctypes.c_void_p]
)
_product.restype = ctypes.c_int


_prepared = getattr(_library, "cutlass_product_prepared", None)
if _prepared is not None:
    _prepared.argtypes = _product.argtypes
    _prepared.restype = _product.restype


def launch_cutlass(a, b, out, stream, prepare_scales=None):
    aq, sa, ga = a
    bq, sb, gb = b
    e, m, k2 = aq.shape
    n = bq.shape[1]
    k = k2 * 2
    if not m:
        return 0

    # The SM1xx scale atom covers 128 rows and 4 K blocks.
    def scratch(rows):
        return sa.new_empty(e * ((rows + 127) // 128) * 128 * (k // 16))

    swa = scratch(m)
    if prepare_scales is None:
        swb = scratch(n)
        product = _product
    else:
        if _prepared is None:
            raise RuntimeError(
                "rebuild build/libcutlass_fp4.so for prepared dense weight scales"
            )
        swb = prepare_scales(sb, stream)
        product = _prepared
    workspace = sa.new_empty(1 << 20)
    gains = ga * gb
    args = (aq, bq, sa, sb, swa, swb, gains, out, workspace)
    rc = product(
        *(t.data_ptr() for t in args), workspace.numel(), e, m, n, k, stream.cuda_stream
    )
    for t in (swa, swb, gains, workspace):
        t.record_stream(stream)
    return rc

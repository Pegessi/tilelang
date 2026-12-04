"""Tests for IsSupportedAddressExpr allowing pure TIRX bitwise/shift/ternary intrinsics in PTO T.Parallel."""

from pathlib import Path
import tempfile
import pytest

import tilelang
import tilelang.ascend.language as T
from tilelang.ascend.target import normalize_pto_target
from tilelang.contrib.pto_toolchain import compile_ptodsl_to_pto, parse_pto_kernel_names
import tilelang.testing


def test_pto_parallel_bitwise_shift_and_if_then_else_addresses_compile():
    pytest.importorskip("ptodsl")
    pytest.importorskip("ptoas")

    @T.prim_func
    def pto_pingpong_parallel(
        A: T.Tensor((2, 256), "float32"),
        Out: T.Tensor((128,), "float32"),
    ):
        with T.Kernel(1):
            ub_a = T.alloc_shared((2, 256), "float32")
            ub_out = T.alloc_shared((128,), "float32")
            T.copy(A, ub_a)
            for k in T.serial(2):
                with T.SimdVF():
                    for i in T.Parallel(128):
                        ub_out[i] = ub_a[k & 1, ((k & 1) << 7) + i] + ub_a[T.if_then_else(k > 0, 1, 0), i]
            T.copy(ub_out, Out)

    target = normalize_pto_target("pto")
    with target:
        src = tilelang.lower(pto_pingpong_parallel, target=target).kernel_source
    with tempfile.TemporaryDirectory() as tmpdir:
        pto_path = Path(tmpdir) / "kernel.pto"
        compile_ptodsl_to_pto(src, parse_pto_kernel_names(src), Path(tmpdir) / "kernel.py", pto_path)
        assert "pto.vmi.vload" in src
        assert pto_path.read_text()


if __name__ == "__main__":
    tilelang.testing.main()

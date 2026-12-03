"""Tests for scalar FP8 relational comparisons inside T.SimtVF on the PTO backend."""

import pytest

import tilelang
import tilelang.ascend.language as T
from tilelang.ascend.target import normalize_pto_target


def _compile_ptodsl_if_available(ptodsl_source: str, tmp_path) -> str:
    pytest.importorskip("ptodsl")
    from tilelang.contrib.pto_toolchain import compile_ptodsl_to_pto, parse_pto_kernel_names

    names = parse_pto_kernel_names(ptodsl_source)
    assert names
    src_file = tmp_path / "kernel_ptodsl.py"
    pto_file = tmp_path / "kernel.pto"
    compile_ptodsl_to_pto(ptodsl_source, names, src_file, pto_file)
    mlir = pto_file.read_text(encoding="utf-8")
    assert mlir.strip()
    return mlir


@pytest.mark.parametrize("fp8_dtype", ["float8_e4m3fn", "float8_e5m2"])
def test_pto_simt_scalar_fp8_comparisons_compile_to_mlir(fp8_dtype, tmp_path):
    @T.prim_func
    def main(
        A: T.Tensor((1,), fp8_dtype),
        B: T.Tensor((1,), fp8_dtype),
        Out: T.Tensor((6,), "int8"),
    ):
        with T.Kernel(1):
            a_ub = T.alloc_shared((1,), fp8_dtype)
            b_ub = T.alloc_shared((1,), fp8_dtype)
            T.copy(A, a_ub)
            T.copy(B, b_ub)
            with T.SimtVF(threads=1):
                Out[0] = T.if_then_else(a_ub[0] < b_ub[0], T.int8(1), T.int8(0))
                Out[1] = T.if_then_else(a_ub[0] <= b_ub[0], T.int8(1), T.int8(0))
                Out[2] = T.if_then_else(a_ub[0] > b_ub[0], T.int8(1), T.int8(0))
                Out[3] = T.if_then_else(a_ub[0] >= b_ub[0], T.int8(1), T.int8(0))
                Out[4] = T.if_then_else(a_ub[0] == b_ub[0], T.int8(1), T.int8(0))
                Out[5] = T.if_then_else(a_ub[0] != b_ub[0], T.int8(1), T.int8(0))

    target = normalize_pto_target("pto")
    with target:
        source = tilelang.lower(main, target=target).kernel_source

    assert source.count("tl.scalar_compare_fp8(") == 6
    for op in ("<", "<=", "==", "!="):
        assert f"tl.scalar_compare_fp8('{op}'" in source
    mlir = _compile_ptodsl_if_available(source, tmp_path)
    assert "pto.ftof" in mlir
    assert "pto.cmpf lt" in mlir
    assert "pto.cmpf le" in mlir
    assert "pto.cmpf eq" in mlir
    assert "pto.cmpf ne" in mlir


if __name__ == "__main__":
    tilelang.testing.main()

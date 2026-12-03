"""Tests for SIMT integer vector bitwise and constant shift codegen on PTO."""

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


@pytest.mark.parametrize("dtype", ["int8", "uint8", "int32", "uint32"])
def test_pto_simt_vector_bitwise_and_constant_shift_compile_to_mlir(dtype, tmp_path):
    @T.prim_func
    def main(
        A: T.Tensor((4,), dtype),
        B: T.Tensor((4,), dtype),
        Out: T.Tensor((8,), dtype),
    ):
        with T.Kernel(1), T.SimtVF(threads=1):
            la = T.alloc_local((4,), dtype)
            lb = T.alloc_local((4,), dtype)
            la[T.Ramp(0, 1, 4)] = A[T.Ramp(0, 1, 4)]
            lb[T.Ramp(0, 1, 4)] = B[T.Ramp(0, 1, 4)]
            va = la[T.Ramp(0, 1, 4)]
            vb = lb[T.Ramp(0, 1, 4)]
            Out[T.Ramp(0, 1, 4)] = (va & vb) | (va ^ vb)
            Out[T.Ramp(4, 1, 4)] = (va << 2) + (vb >> 1)

    target = normalize_pto_target("pto")
    with target:
        source = tilelang.lower(main, target=target).kernel_source

    for token in (" & ", " | ", " ^ ", " << 2", " >> 1"):
        assert token in source
    _compile_ptodsl_if_available(source, tmp_path)


if __name__ == "__main__":
    tilelang.testing.main()

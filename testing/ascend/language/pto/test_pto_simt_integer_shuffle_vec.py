"""Tests for GM/UB integer vector lane extraction and unsigned signedness in ptodsl/simt.py."""

import pytest

pytest.importorskip("ptodsl")
import tilelang
import tilelang.ascend.language as T
from tilelang.ascend.target import normalize_pto_target
from tilelang.contrib.pto_toolchain import compile_ptodsl_to_pto, parse_pto_kernel_names
from tvm import tirx


@pytest.mark.parametrize("dtype", ["int32", "uint32", "int8", "uint8"])
def test_pto_simt_gm_integer_vector_shuffle_extracts_cleanly(dtype, tmp_path):
    @T.prim_func
    def main(A: T.Tensor((2,), dtype), B: T.Tensor((1,), dtype)):
        with T.Kernel(1), T.SimtVF(threads=1):
            v = A[T.Ramp(0, 1, 2)]
            B[0] = tirx.Shuffle([v], [1])

    target = normalize_pto_target("pto")
    with target:
        source = tilelang.lower(main, target=target).kernel_source
    src_file = tmp_path / "kernel.py"
    pto_file = tmp_path / "kernel.pto"
    compile_ptodsl_to_pto(source, parse_pto_kernel_names(source), src_file, pto_file)
    assert pto_file.read_text(encoding="utf-8").strip()


def test_pto_simt_shuffle_vec_preserves_unsigned_integer_signedness(tmp_path):
    source = """
import tilelang.contrib.ptodsl as tl
from ptodsl import pto

@pto.jit(name="u32_shuffle_shr", kernel_kind="vector", target="a5", mode="explicit")
def u32_shuffle_shr(out_ptr: pto.ptr(pto.ui32, "gm")):
    pto.init_core()
    with pto.simt(1, 1, 1):
        v = tl.vector_from_list(pto.ui32, [pto.const(0x80000000, dtype=pto.ui32), pto.const(1, dtype=pto.ui32)])
        lane0 = tl.shuffle_vec(pto.ui32, (v,), (0,))
        pto.store(lane0 >> pto.const(1, dtype=pto.ui32), out_ptr, 0)
"""
    src_file = tmp_path / "u32_kernel.py"
    pto_file = tmp_path / "u32_kernel.pto"
    compile_ptodsl_to_pto(source, ["u32_shuffle_shr"], src_file, pto_file)
    mlir = pto_file.read_text(encoding="utf-8")
    assert "pto.shru" in mlir or "ui32" in mlir
    assert "pto.shrs" not in mlir

"""Tests for CodeGenTileLangPTO handling FloatImm in unary math and scalar FP8 literals."""

from pathlib import Path
import tempfile
import pytest

import tilelang
import tilelang.ascend.language as T
from tilelang.ascend.target import normalize_pto_target
from tilelang.contrib.pto_toolchain import compile_ptodsl_to_pto, parse_pto_kernel_names
import tilelang.testing


def test_pto_unary_math_on_float_immediates_compiles():
    pytest.importorskip("ptodsl")
    pytest.importorskip("ptoas")

    @T.prim_func
    def pto_unary_imm(Out32: T.Tensor((32,), "float32"), Out16: T.Tensor((32,), "float16")):
        with T.Kernel(1), T.SimtVF(threads=32):
            tx = T.get_thread_binding(0)
            Out32[tx] = T.exp(T.float32(2.0)) + T.rsqrt(T.float32(4.0))
            Out16[tx] = T.sqrt(T.float16(9.0))

    target = normalize_pto_target("pto")
    with target:
        src = tilelang.lower(pto_unary_imm, target=target).kernel_source
    with tempfile.TemporaryDirectory() as tmpdir:
        pto_path = Path(tmpdir) / "kernel.pto"
        compile_ptodsl_to_pto(src, parse_pto_kernel_names(src), Path(tmpdir) / "kernel.py", pto_path)
        assert pto_path.read_text()


def test_pto_scalar_fp8_floatimm_store_compiles():
    pytest.importorskip("ptodsl")
    pytest.importorskip("ptoas")

    @T.prim_func
    def pto_fp8_imm(
        OutE4: T.Tensor((32,), "float8_e4m3fn"),
        OutE5: T.Tensor((32,), "float8_e5m2"),
    ):
        with T.Kernel(1), T.SimtVF(threads=32):
            tx = T.get_thread_binding(0)
            OutE4[tx] = tilelang.tvm.tirx.FloatImm("float8_e4m3fn", 1.5)
            OutE5[tx] = tilelang.tvm.tirx.FloatImm("float8_e5m2", -2.0)

    target = normalize_pto_target("pto")
    with target:
        src = tilelang.lower(pto_fp8_imm, target=target).kernel_source
    with tempfile.TemporaryDirectory() as tmpdir:
        pto_path = Path(tmpdir) / "kernel.pto"
        compile_ptodsl_to_pto(src, parse_pto_kernel_names(src), Path(tmpdir) / "kernel.py", pto_path)
        assert pto_path.read_text()


if __name__ == "__main__":
    tilelang.testing.main()

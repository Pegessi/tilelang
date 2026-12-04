"""Tests for CodeGenTileLangPTO adapting unsigned runtime For loop bounds to pto.index."""

from pathlib import Path
import tempfile
import pytest

import tilelang
import tilelang.ascend.language as T
from tilelang.ascend.target import normalize_pto_target
from tilelang.contrib.pto_toolchain import compile_ptodsl_to_pto, parse_pto_kernel_names
import tilelang.testing


def test_pto_uint32_and_uint64_runtime_serial_and_unroll_loops_compile():
    pytest.importorskip("ptodsl")
    pytest.importorskip("ptoas")

    @T.prim_func
    def pto_uint_loops(Out: T.Tensor((32,), "int32"), n32: T.uint32, n64: T.uint64):
        with T.Kernel(1), T.SimtVF(threads=32):
            tx = T.get_thread_binding(0)
            acc = T.alloc_var("int32", init=0)
            for i in T.serial(T.uint32(0), n32):
                acc = acc + T.cast(i, "int32")
            for j in T.unroll(T.uint64(0), n64):
                acc = acc + T.cast(j, "int32")
            Out[tx] = acc

    target = normalize_pto_target("pto")
    with target:
        src = tilelang.lower(pto_uint_loops, target=target).kernel_source
    assert "pto.cast(n32, pto.index)" in src
    assert "pto.cast(n64, pto.index)" in src
    with tempfile.TemporaryDirectory() as tmpdir:
        pto_path = Path(tmpdir) / "kernel.pto"
        compile_ptodsl_to_pto(src, parse_pto_kernel_names(src), Path(tmpdir) / "kernel.py", pto_path)
        mlir_text = pto_path.read_text()
    assert "scf.for" in mlir_text


if __name__ == "__main__":
    tilelang.testing.main()

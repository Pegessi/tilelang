"""Tests for scoping Philox RNG state per T.SimtVF block on AscendC and PTO."""

from pathlib import Path
import tempfile
import pytest

import tilelang
import tilelang.ascend.language as T
from tilelang.ascend.target import normalize_pto_target
from tilelang.contrib.pto_toolchain import compile_ptodsl_to_pto, parse_pto_kernel_names
import tilelang.testing


def test_second_simtvf_without_rng_init_is_rejected_on_ascend_and_pto():
    @T.prim_func
    def missing_second_init(A: T.Tensor((32,), "float32"), B: T.Tensor((32,), "float32")):
        with T.Kernel(1):
            with T.SimtVF(threads=32):
                tx = T.get_thread_binding(0)
                T.rng_init(42, 0, tx)
                A[tx] = T.rng_rand_float()
            with T.SimtVF(threads=32):
                tx = T.get_thread_binding(0)
                B[tx] = T.rng_rand_float()

    with tilelang.tvm.target.Target("ascend"), pytest.raises(tilelang.tvm.error.InternalError, match="T.rng_init"):
        tilelang.lower(missing_second_init, target="ascend")

    target = normalize_pto_target("pto")
    with target, pytest.raises(tilelang.tvm.error.InternalError, match="rng_init"):
        tilelang.lower(missing_second_init, target=target)


def test_two_simtvf_blocks_each_with_rng_init_compile_cleanly():
    @T.prim_func
    def both_init(A: T.Tensor((32,), "float32"), B: T.Tensor((32,), "float32")):
        with T.Kernel(1):
            with T.SimtVF(threads=32):
                tx = T.get_thread_binding(0)
                T.rng_init(42, 0, tx)
                A[tx] = T.rng_rand_float()
            with T.SimtVF(threads=32):
                tx = T.get_thread_binding(0)
                T.rng_init(99, 1, tx)
                B[tx] = T.rng_rand_float()

    with tilelang.tvm.target.Target("ascend"):
        asc_src = tilelang.lower(both_init, target="ascend").kernel_source
    assert asc_src.count("AscendPhiloxState __asc_rng_state;") == 2

    pytest.importorskip("ptodsl")
    pytest.importorskip("ptoas")
    target = normalize_pto_target("pto")
    with target:
        pto_src = tilelang.lower(both_init, target=target).kernel_source
    with tempfile.TemporaryDirectory() as tmpdir:
        pto_path = Path(tmpdir) / "kernel.pto"
        compile_ptodsl_to_pto(pto_src, parse_pto_kernel_names(pto_src), Path(tmpdir) / "kernel.py", pto_path)
        assert pto_path.read_text()


if __name__ == "__main__":
    tilelang.testing.main()

"""Tests for AnalyzeBufferAccess handling int64-shaped and int64-indexed UB buffers in PTO T.Parallel."""

import pytest

import tilelang
import tilelang.ascend.language as T
from tilelang.ascend.target import normalize_pto_target
import tilelang.testing


def test_pto_parallel_int64_shaped_and_indexed_ub_access_lowers_cleanly():
    pytest.importorskip("ptodsl")

    @T.prim_func
    def pto_int64_buffer_access(
        A: T.Tensor((128,), "float32"),
        C: T.Tensor((128,), "float32"),
    ):
        with T.Kernel(1):
            work = T.alloc_shared((T.int64(128),), "float32")
            out = T.alloc_shared((128,), "float32")
            T.copy(A, work)
            with T.SimdVF(lanes=64):
                for i in T.Parallel(128):
                    out[i] = work[T.int64(0) + i] + work[i // 64]
            T.copy(out, C)

    target = normalize_pto_target("pto")
    with target:
        src = tilelang.lower(pto_int64_buffer_access, target=target).kernel_source
    assert "pto.vmi.vload" in src
    assert "pto.vmi.vbrc" in src


if __name__ == "__main__":
    tilelang.testing.main()

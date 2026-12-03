"""Tests for InferPtoParallelLayout rejecting non-int32 T.Parallel loop variables cleanly."""

import pytest

import tilelang
import tilelang.ascend.language as T
from tilelang.ascend.target import normalize_pto_target
import tilelang.testing


def test_pto_parallel_1d_int64_loop_var_raises_value_error():
    @T.prim_func
    def pto_parallel_1d_int64(
        A: T.Tensor((128,), "float32"),
        C: T.Tensor((128,), "float32"),
    ):
        with T.Kernel(1):
            work = T.alloc_shared((128,), "float32")
            out = T.alloc_shared((128,), "float32")
            T.copy(A, work)
            with T.SimdVF():
                for i in T.Parallel(T.int64(128)):
                    out[i] = work[i]
            T.copy(out, C)

    target = normalize_pto_target("pto")
    with target, pytest.raises(ValueError, match="requires int32 T.Parallel loop variables"):
        tilelang.lower(pto_parallel_1d_int64, target=target)


def test_pto_parallel_2d_int64_inner_loop_var_raises_value_error():
    @T.prim_func
    def pto_parallel_2d_int64(
        A: T.Tensor((4, 64), "float32"),
        C: T.Tensor((4, 64), "float32"),
    ):
        with T.Kernel(1):
            work = T.alloc_shared((4, 64), "float32")
            out = T.alloc_shared((4, 64), "float32")
            T.copy(A, work)
            with T.SimdVF():
                for i, j in T.Parallel(4, T.int64(64)):
                    out[i, j] = work[i, j]
            T.copy(out, C)

    target = normalize_pto_target("pto")
    with target, pytest.raises(ValueError, match="requires int32 T.Parallel loop variables"):
        tilelang.lower(pto_parallel_2d_int64, target=target)


if __name__ == "__main__":
    tilelang.testing.main()

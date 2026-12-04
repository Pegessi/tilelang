"""Tests for VerifyParallelToPTO diagnosing T.reduce_* inside T.SimdVF without T.Parallel."""

import pytest

import tilelang
import tilelang.ascend.language as T
from tilelang.ascend.target import normalize_pto_target
import tilelang.testing


@pytest.mark.parametrize("reduce_fn", [T.reduce_sum, T.reduce_max, T.reduce_min])
def test_pto_simdvf_reduce_without_parallel_reports_verify_diagnostic(reduce_fn):
    @T.prim_func
    def pto_simdvf_reduce(A: T.Tensor((128,), "float32"), Out: T.Tensor((1,), "float32")):
        with T.Kernel(1):
            ub_a = T.alloc_shared((128,), "float32")
            ub_out = T.alloc_shared((1,), "float32")
            T.copy(A, ub_a)
            with T.SimdVF():
                reduce_fn(ub_a, ub_out, dim=-1)
            T.copy(ub_out, Out)

    target = normalize_pto_target("pto")
    with (
        target,
        pytest.raises(
            tilelang.tvm.error.InternalError,
            match=r"\[VerifyParallelToPTO\] expression: cross-lane reduce is not supported",
        ),
    ):
        tilelang.lower(pto_simdvf_reduce, target=target)


if __name__ == "__main__":
    tilelang.testing.main()

"""Tests for 64-bit MTE byte-stride preservation across multi-GiB and large FP4 tensors."""

import pytest

import tilelang
import tilelang.ascend.language as T
from tilelang.ascend.target import normalize_pto_target
import tilelang.testing


def _make_gm_to_l1_4gib_stride():
    @T.prim_func
    def gm_to_l1_4gib_stride(
        A: T.StridedTensor((16, 16), (T.int64(1073741824), T.int64(1)), "float32"),
        Out: T.Tensor((16, 16), "float32"),
    ):
        with T.Kernel(1):
            a_l1 = T.alloc_l1((16, 16), "float32")
            a_l0 = T.alloc_l0a((16, 16), "float32")
            b_l1 = T.alloc_l1((16, 16), "float32")
            b_l0 = T.alloc_l0b((16, 16), "float32")
            acc = T.alloc_l0c((16, 16), "float32")
            T.copy(A, a_l1)
            T.clear(b_l1)
            T.copy(a_l1, a_l0)
            T.copy(b_l1, b_l0)
            T.gemm(a_l0, b_l0, acc, transpose_B=True, clear_accum=True)
            T.copy(acc, Out)

    return gm_to_l1_4gib_stride


def test_gm_to_l1_4gib_stride_ascend_and_pto():
    kernel = _make_gm_to_l1_4gib_stride()
    with tilelang.tvm.target.Target("ascend"):
        asc_src = tilelang.lower(kernel, target="ascend").kernel_source
    assert "4294967296" in asc_src

    pytest.importorskip("ptodsl")
    pto_target = normalize_pto_target("pto")
    with pto_target:
        pto_src = tilelang.lower(kernel, target=pto_target).kernel_source
    assert "4294967296" in pto_src


def test_gm_to_ub_fp4_512mib_batch_stride():
    @T.prim_func
    def gm_to_ub_fp4_512mib_stride(
        X: T.Tensor((2, 16384, 65536), "float4_e2m1fn"),
        Y: T.Tensor((2, 64), "float4_e2m1fn"),
    ):
        with T.Kernel(1):
            ub = T.alloc_shared((2, 64), "float4_e2m1fn")
            T.copy(X[:, 0, :64], ub)
            T.copy(ub, Y)

    with tilelang.tvm.target.Target("ascend"):
        src = tilelang.lower(gm_to_ub_fp4_512mib_stride, target="ascend").kernel_source
    assert "536870912" in src


if __name__ == "__main__":
    tilelang.testing.main()

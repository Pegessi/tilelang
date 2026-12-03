"""Tests for LegalizePTOVMIMemoryAccess handling unsigned indices with negative strides."""

import pytest

import tilelang
import tilelang.ascend.language as T
from tilelang.ascend.target import normalize_pto_target
import tilelang.testing


def test_pto_vmi_uint32_index_negative_stride_lowers_cleanly():
    pytest.importorskip("ptodsl")

    @T.prim_func
    def pto_vmi_uint32_neg_stride(A: T.Tensor((256,), "float32"), C: T.Tensor((64,), "float32"), k: T.uint32):
        with T.Kernel(1):
            T.assume(k >= T.uint32(64))
            T.assume(k < T.uint32(128))
            work = T.alloc_shared((256,), "float32")
            out = T.alloc_shared((64,), "float32")
            T.copy(A, work)
            with T.SimdVF():
                mask = T.vmi.create_mask(64, size=64)
                v = T.vmi.vload(work[k], size=64, group=4, stride=-1)
                T.vmi.vstore(v, out[0], mask)
            T.copy(out, C)

    target = normalize_pto_target("pto")
    with target:
        src = tilelang.lower(pto_vmi_uint32_neg_stride, target=target).kernel_source
    assert "pto.vmi.vload" in src


def test_pto_vmi_uint64_index_negative_stride_lowers_cleanly():
    pytest.importorskip("ptodsl")

    @T.prim_func
    def pto_vmi_uint64_neg_stride(A: T.Tensor((256,), "float32"), C: T.Tensor((64,), "float32"), k: T.uint64):
        with T.Kernel(1):
            T.assume(k >= T.uint64(64))
            T.assume(k < T.uint64(128))
            work = T.alloc_shared((256,), "float32")
            out = T.alloc_shared((64,), "float32")
            T.copy(A, work)
            with T.SimdVF():
                mask = T.vmi.create_mask(64, size=64)
                v = T.vmi.vload(work[k], size=64, group=4, stride=-1)
                T.vmi.vstore(v, out[0], mask)
            T.copy(out, C)

    target = normalize_pto_target("pto")
    with target:
        src = tilelang.lower(pto_vmi_uint64_neg_stride, target=target).kernel_source
    assert "pto.vmi.vload" in src


if __name__ == "__main__":
    tilelang.testing.main()

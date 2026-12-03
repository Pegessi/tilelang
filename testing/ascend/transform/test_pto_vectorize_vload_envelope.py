"""Tests for VectorizeParallelToPTO declaring 2048-bit physical vload envelope on tl.access_ptr."""

import pytest

import tilelang
import tilelang.ascend.language as T
from tilelang.ascend.target import normalize_pto_target
import tilelang.testing


def test_pto_vectorize_vload_rejects_cross_version_slot_physical_overread():
    pytest.importorskip("ptodsl")

    @T.prim_func
    def pto_versioned_slot_overread(
        A: T.Tensor((144,), "float16"),
        C: T.Tensor((128,), "float16"),
    ):
        with T.Kernel(1):
            work = T.alloc_shared((72,), "float16")
            out = T.alloc_shared((64,), "float16")
            T.annotate_buffer_versions({work: 2})
            for w in T.serial(2):
                T.copy(A[w * 72 : w * 72 + 72], work)
                with T.SimdVF(lanes=64):
                    for i in T.Parallel(64):
                        out[i] = work[i]
                T.copy(out, C[w * 64 : w * 64 + 64])

    target = normalize_pto_target("pto")
    with target, pytest.raises(tilelang.tvm.error.InternalError, match="crosses a 32-byte-aligned version slot"):
        tilelang.lower(pto_versioned_slot_overread, target=target)


def test_pto_vectorize_vload_allows_256b_padded_version_slot():
    pytest.importorskip("ptodsl")

    @T.prim_func
    def pto_versioned_slot_valid(
        A: T.Tensor((272,), "float16"),
        C: T.Tensor((128,), "float16"),
    ):
        with T.Kernel(1):
            work = T.alloc_shared((136,), "float16")
            out = T.alloc_shared((64,), "float16")
            T.annotate_buffer_versions({work: 2})
            for w in T.serial(2):
                T.copy(A[w * 136 : w * 136 + 136], work)
                with T.SimdVF(lanes=64):
                    for i in T.Parallel(64):
                        out[i] = work[i]
                T.copy(out, C[w * 64 : w * 64 + 64])

    target = normalize_pto_target("pto")
    with target:
        src = tilelang.lower(pto_versioned_slot_valid, target=target).kernel_source
    assert "pto.vmi.vload" in src


if __name__ == "__main__":
    tilelang.testing.main()

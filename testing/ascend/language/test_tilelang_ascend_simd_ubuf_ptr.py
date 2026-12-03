"""Tests for ordinary T.simd.vld, vld2, vsts, and vst2 on mutable make_ubuf_ptr handles."""

import pytest

import tilelang
import tilelang.ascend.language as T
import tilelang.testing


def test_simd_ordinary_vld_and_vsts_on_mutable_ubuf_ptr():
    @T.prim_func
    def tail_load_store_ubuf_ptr(A: T.Tensor((128,), "float32"), B: T.Tensor((128,), "float32")):
        with T.Kernel(1):
            src_ub = T.alloc_shared((128,), "float32")
            dst_ub = T.alloc_shared((128,), "float32")
            T.copy(A, src_ub)
            with T.SimdVF():
                src_ptr = T.simd.make_ubuf_ptr(T.access_ptr(src_ub[0], "r", extent=128), "float32")
                dst_ptr = T.simd.make_ubuf_ptr(T.access_ptr(dst_ub[0], "w", extent=128), "float32")
                first, src_ptr = T.simd.vld(src_ptr, "NORM", post_inc=64)
                second = T.simd.vld(src_ptr, "NORM")
                T.simd.vsts(dst_ub[0], first)
                T.simd.vsts(dst_ptr, second)
            T.copy(dst_ub, B)

    with tilelang.tvm.target.Target("ascend"):
        source = tilelang.lower(tail_load_store_ubuf_ptr, target="ascend").kernel_source
    assert "vlds_norm_postupdate" in source
    assert "vlds_norm<" in source
    assert "vsts_norm(" in source


def test_simd_vld2_and_vst2_on_mutable_ubuf_ptr():
    @T.prim_func
    def deinterleave_interleave_ubuf_ptr(A: T.Tensor((128,), "float32"), B: T.Tensor((128,), "float32")):
        with T.Kernel(1):
            src_ub = T.alloc_shared((128,), "float32")
            dst_ub = T.alloc_shared((128,), "float32")
            T.copy(A, src_ub)
            with T.SimdVF():
                src_ptr = T.simd.make_ubuf_ptr(T.access_ptr(src_ub[0], "r", extent=128), "float32")
                dst_ptr = T.simd.make_ubuf_ptr(T.access_ptr(dst_ub[0], "w", extent=128), "float32")
                v0, v1 = T.simd.vld2(src_ptr, dist="DINTLV_B32")
                T.simd.vst2(dst_ptr, v0, v1)
            T.copy(dst_ub, B)

    with tilelang.tvm.target.Target("ascend"):
        source = tilelang.lower(deinterleave_interleave_ubuf_ptr, target="ascend").kernel_source
    assert "vld_x2<float>" in source
    assert "vst_x2(" in source


def test_simd_vsts_rejects_mismatched_ubuf_ptr_dtype():
    with pytest.raises(TypeError, match="pointer dtype"):

        @T.prim_func
        def bad_store(A: T.Tensor((64,), "float32"), B: T.Tensor((128,), "float16")):
            with T.Kernel(1):
                src_ub = T.alloc_shared((64,), "float32")
                dst_ub = T.alloc_shared((128,), "float16")
                T.copy(A, src_ub)
                with T.SimdVF():
                    dst_ptr = T.simd.make_ubuf_ptr(T.access_ptr(dst_ub[0], "w", extent=128), "float16")
                    v = T.simd.vld(src_ub[0], "NORM")
                    T.simd.vsts(dst_ptr, v)
                T.copy(dst_ub, B)


if __name__ == "__main__":
    tilelang.testing.main()

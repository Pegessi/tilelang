"""Tests for TL_FORCE_LET_INLINE=True preserving tl.simd.* and tl.vmi.* Bind statements."""

import pytest

import tilelang
import tilelang.ascend.language as T
from tilelang.ascend.target import normalize_pto_target
import tilelang.testing


def test_let_inline_preserves_simd_pair_and_predicate_bindings_ascend():
    @T.prim_func
    def ascend_postinc_and_vintlv(A: T.Tensor((128,), "float32"), B: T.Tensor((128,), "float32")):
        with T.Kernel(1):
            src = T.alloc_shared((128,), "float32")
            dst = T.alloc_shared((128,), "float32")
            T.copy(A, src)
            with T.SimdVF():
                ptr = T.simd.make_ubuf_ptr(T.access_ptr(src[0], "r", extent=128), "float32")
                first, ptr = T.simd.vld(ptr, "NORM", post_inc=64)
                second, ptr = T.simd.vld(ptr, "NORM", post_inc=0)
                y0, y1 = T.simd.vintlv(first, second)
                T.simd.vsts(dst[0], y0)
                T.simd.vsts(dst[64], y1)
            T.copy(dst, B)

    with (
        tilelang.tvm.target.Target("ascend"),
        tilelang.tvm.transform.PassContext(config={tilelang.PassConfigKey.TL_FORCE_LET_INLINE: True}),
    ):
        source = tilelang.lower(ascend_postinc_and_vintlv, target="ascend").kernel_source
    assert source.count("_postupdate") == 2


def test_let_inline_preserves_simd_pair_bindings_pto():
    pytest.importorskip("ptodsl")

    @T.prim_func
    def pto_vintlv_kernel(A: T.Tensor((128,), "float32"), B: T.Tensor((128,), "float32")):
        with T.Kernel(1):
            a_ub = T.alloc_shared((128,), "float32")
            b_ub = T.alloc_shared((128,), "float32")
            T.copy(A, a_ub)
            with T.SimdVF():
                x0 = T.simd.vld(a_ub[0])
                x1 = T.simd.vld(a_ub[64])
                y0, y1 = T.simd.vintlv(x0, x1)
                T.simd.vsts(b_ub[0], y0)
                T.simd.vsts(b_ub[64], y1)
            T.copy(b_ub, B)

    target = normalize_pto_target("pto")
    with target, tilelang.tvm.transform.PassContext(config={tilelang.PassConfigKey.TL_FORCE_LET_INLINE: True}):
        source = tilelang.lower(pto_vintlv_kernel, target=target).kernel_source
    assert "pto.vintlv" in source


if __name__ == "__main__":
    tilelang.testing.main()

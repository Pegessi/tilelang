"""Tests for RewriteDualCopy preserving symbolic runtime-tail region bounds."""

import tilelang
import tilelang.ascend.language as T
import tilelang.testing


def test_rewrite_dual_copy_preserves_symbolic_runtime_tail_bounds():
    @T.prim_func
    def dual_copy_tail(
        X_gm: T.Tensor((64, 64), "float32"),
        Y_gm: T.Tensor((64, 64), "float32"),
        actual_m: T.int32,
    ):
        with T.MixedKernel(1) as (pid, sid):
            a_l1 = T.alloc_l1((16, 16), "float16")
            b_l1 = T.alloc_l1((16, 16), "float16")
            c_l0c = T.alloc_l0c((16, 16), "float32")
            x_ub = T.alloc_shared((32, 64), "float32")
            T.fill(a_l1, 0.0)
            T.fill(b_l1, 0.0)
            T.dual_copy(X_gm[0:actual_m, 0:64], x_ub)
            T.dual_copy(x_ub, Y_gm[0:actual_m, 0:64])
            T.gemm(a_l1, b_l1, c_l0c, transpose_B=True, clear_accum=True)

    with tilelang.tvm.target.Target("ascend"):
        artifact = tilelang.lower(dual_copy_tail, target="ascend")

    source = artifact.kernel_source
    assert "actual_m" in source, f"Expected actual_m bound in lowered kernel:\n{source}"


def test_rewrite_dual_copy_static_full_tile_unchanged():
    @T.prim_func
    def dual_copy_static(
        X_gm: T.Tensor((64, 64), "float32"),
        Y_gm: T.Tensor((64, 64), "float32"),
    ):
        with T.MixedKernel(1) as (pid, sid):
            a_l1 = T.alloc_l1((16, 16), "float16")
            b_l1 = T.alloc_l1((16, 16), "float16")
            c_l0c = T.alloc_l0c((16, 16), "float32")
            x_ub = T.alloc_shared((32, 64), "float32")
            T.fill(a_l1, 0.0)
            T.fill(b_l1, 0.0)
            T.dual_copy(X_gm[0:64, 0:64], x_ub)
            T.dual_copy(x_ub, Y_gm[0:64, 0:64])
            T.gemm(a_l1, b_l1, c_l0c, transpose_B=True, clear_accum=True)

    with tilelang.tvm.target.Target("ascend"):
        artifact = tilelang.lower(dual_copy_static, target="ascend")
    assert "asc_copy_ub2gm" in artifact.kernel_source


if __name__ == "__main__":
    tilelang.testing.main()

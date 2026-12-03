"""Tests for ResolveCore constraining flexible tasks inside Vector-exited loop_break loops."""

import tilelang
import tilelang.ascend.language as T
import tilelang.testing


def test_resolve_core_places_flexible_scalar_store_in_vector_loop_break_on_vector():
    @T.prim_func
    def resolve_core_loop_break_kernel(
        A: T.Tensor((16, 16), "float16"),
        B: T.Tensor((16, 16), "float16"),
        C: T.Tensor((16, 16), "float32"),
        pred: T.Tensor((16,), "int32"),
        out: T.Tensor((16,), "int32"),
    ):
        with T.Kernel(1):
            a_l1 = T.alloc_l1((16, 16), "float16")
            b_l1 = T.alloc_l1((16, 16), "float16")
            acc = T.alloc_l0c((16, 16), "float32")
            ub_pred = T.alloc_shared((16,), "int32")
            T.copy(A, a_l1)
            T.copy(B, b_l1)
            T.gemm(a_l1, b_l1, acc, transpose_B=True, clear_accum=True)
            T.copy(acc, C)
            T.copy(pred, ub_pred)
            for i in T.serial(16):
                if ub_pred[i] == 0:
                    T.loop_break()
                out[i] = i

    with tilelang.tvm.target.Target("ascend"):
        artifact = tilelang.lower(resolve_core_loop_break_kernel, target="ascend")
    assert "break;" in artifact.kernel_source


if __name__ == "__main__":
    tilelang.testing.main()

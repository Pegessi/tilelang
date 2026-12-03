"""Tests for SimdVF T.reduce keepdim 2D outputs and 2D input rank validation."""

import pytest

import tilelang
import tilelang.ascend.language as T
import tilelang.testing


@pytest.mark.parametrize("dim,out_shape", [(1, (64, 1)), (0, (1, 64))])
def test_simdvf_reduce_keepdim_2d_output_lowers_cleanly(dim, out_shape):
    @T.prim_func
    def simdvf_reduce_keepdim(A: T.Tensor((64, 64), "float32"), B: T.Tensor(out_shape, "float32")):
        with T.Kernel(1):
            a_ub = T.alloc_shared((64, 64), "float32")
            b_ub = T.alloc_shared(out_shape, "float32")
            T.copy(A, a_ub)
            with T.SimdVF():
                T.reduce_sum(a_ub, b_ub, dim=dim, clear=True)
            T.copy(b_ub, B)

    with tilelang.tvm.target.Target("ascend"):
        artifact = tilelang.lower(simdvf_reduce_keepdim, target="ascend")
    assert "simd_inst::" in artifact.kernel_source


def test_simdvf_reduce_rejects_non_2d_input_with_value_error():
    with pytest.raises(ValueError, match="2D input buffer"):

        @T.prim_func
        def bad_3d_reduce(A: T.Tensor((2, 16, 64), "float32"), B: T.Tensor((2, 16), "float32")):
            with T.Kernel(1):
                a_ub = T.alloc_shared((2, 16, 64), "float32")
                b_ub = T.alloc_shared((2, 16), "float32")
                T.copy(A, a_ub)
                with T.SimdVF():
                    T.reduce_max(a_ub, b_ub, dim=2, clear=True)
                T.copy(b_ub, B)


if __name__ == "__main__":
    tilelang.testing.main()

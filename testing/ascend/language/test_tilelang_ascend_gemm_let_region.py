"""Tests for T.gemm preserving slice offsets and extents on let-bound BufferRegion operands."""

import tilelang.ascend.language as T
import tilelang.testing


def test_l0_gemm_let_bound_subtile_slice_preserves_region_extents():
    @T.prim_func
    def padded_l0_gemm(
        A: T.Tensor((128, 32), "float32"),
        B: T.Tensor((128, 32), "float32"),
        C: T.Tensor((128, 128), "float32"),
    ):
        with T.Kernel(1):
            a_l0 = T.alloc_l0a((128, 32), "float32")
            b_l0 = T.alloc_l0b((128, 32), "float32")
            c_l0 = T.alloc_l0c((128, 128), "float32")
            a_sub = a_l0[:, 4:28]
            b_sub = b_l0[:, 4:28]
            T.gemm(a_sub, b_sub, c_l0, transpose_B=True, clear_accum=True)

    script = padded_l0_gemm.script()
    assert "T.region(a_l0[0, 4], 1, 128, 24)" in script, f"Unexpected A region in:\n{script}"
    assert "T.region(b_l0[0, 4], 1, 128, 24)" in script, f"Unexpected B region in:\n{script}"


def test_l1_gemm_let_bound_pingpong_slot_preserves_index_and_shape():
    @T.prim_func
    def pingpong_l1_gemm(C: T.Tensor((128, 128), "float32")):
        with T.Kernel(1):
            a_l1 = T.alloc_l1((2, 128, 64), "float16")
            b_l1 = T.alloc_l1((2, 128, 64), "float16")
            c_l0 = T.alloc_l0c((128, 128), "float32")
            for k in range(2):
                a_slot = a_l1[k % 2, :, :]
                b_slot = b_l1[k % 2, :, :]
                T.gemm(a_slot, b_slot, c_l0, transpose_B=True, clear_accum=(k == 0))

    script = pingpong_l1_gemm.script()
    assert "T.region(a_l1[k % 2, 0, 0], 1, 1, 128, 64)" in script, f"Unexpected pingpong A region in:\n{script}"


if __name__ == "__main__":
    tilelang.testing.main()

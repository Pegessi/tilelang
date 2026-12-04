"""Regression tests for int64 slice bounds in Ascend LowerL1Fill and GM->L1 OOB padding."""

import tilelang
import tilelang.ascend.language as T
from tilelang.ascend.target import normalize_ascend_target


def test_l1_fill_with_int64_slice_bounds():
    @T.prim_func
    def main(A: T.Tensor((16, 32), "float16"), C: T.Tensor((16, 16), "float32")):
        with T.Kernel(1):
            a_l1 = T.alloc_l1((16, 32), "float16")
            b_l1 = T.alloc_l1((16, 32), "float16")
            a_l0 = T.alloc_l0a((16, 32), "float16")
            b_l0 = T.alloc_l0b((16, 32), "float16")
            acc = T.alloc_l0c((16, 16), "float32")
            T.copy(A, a_l1)
            T.fill(a_l1[T.int64(0) : T.int64(16), T.int64(0) : T.int64(32)], 0)
            T.copy(A, b_l1)
            T.copy(a_l1, a_l0)
            T.copy(b_l1, b_l0)
            T.gemm(a_l0, b_l0, acc, transpose_B=True, clear_accum=True)
            T.copy(acc, C)

    target = normalize_ascend_target("ascend")
    with target:
        art = tilelang.lower(main, target=target, enable_device_compile=False)
    assert "asc_fill_l1" in art.kernel_source


def test_gm_to_l1_oob_padding_with_int64_source_slices():
    @T.prim_func
    def col_pad_kernel(
        A: T.Tensor((32, 12), "bfloat16"),
        B: T.Tensor((32, 32), "bfloat16"),
        C: T.Tensor((32, 32), "float32"),
    ):
        with T.Kernel(1):
            a_l1 = T.alloc_l1((32, 32), "bfloat16")
            b_l1 = T.alloc_l1((32, 32), "bfloat16")
            a_l0 = T.alloc_l0a((32, 32), "bfloat16")
            b_l0 = T.alloc_l0b((32, 32), "bfloat16")
            acc = T.alloc_l0c((32, 32), "float32")
            T.copy(A[T.int64(0) : T.int64(32), T.int64(0) : T.int64(32)], a_l1)
            T.copy(B, b_l1)
            T.copy(a_l1, a_l0)
            T.copy(b_l1, b_l0)
            T.gemm(a_l0, b_l0, acc, transpose_B=True, clear_accum=True)
            T.copy(acc, C)

    @T.prim_func
    def row_pad_kernel(
        A: T.Tensor((24, 32), "bfloat16"),
        B: T.Tensor((32, 32), "bfloat16"),
        C: T.Tensor((32, 32), "float32"),
    ):
        with T.Kernel(1):
            a_l1 = T.alloc_l1((32, 32), "bfloat16")
            b_l1 = T.alloc_l1((32, 32), "bfloat16")
            a_l0 = T.alloc_l0a((32, 32), "bfloat16")
            b_l0 = T.alloc_l0b((32, 32), "bfloat16")
            acc = T.alloc_l0c((32, 32), "float32")
            T.copy(A[T.int64(0) : T.int64(32), T.int64(0) : T.int64(32)], a_l1)
            T.copy(B, b_l1)
            T.copy(a_l1, a_l0)
            T.copy(b_l1, b_l0)
            T.gemm(a_l0, b_l0, acc, transpose_B=True, clear_accum=True)
            T.copy(acc, C)

    target = normalize_ascend_target("ascend")
    with target:
        col_art = tilelang.lower(col_pad_kernel, target=target, enable_device_compile=False)
        row_art = tilelang.lower(row_pad_kernel, target=target, enable_device_compile=False)
    assert "asc_fill_l1" in col_art.kernel_source
    assert "asc_fill_l1" in row_art.kernel_source

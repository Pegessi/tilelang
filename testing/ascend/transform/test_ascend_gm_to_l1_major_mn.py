"""Tests for GM->L1 DMA transpose parity on AscendFractalKind::kMajorMN buffers."""

import pytest

import tilelang
import tilelang.ascend.language as T
from tilelang.ascend.target import normalize_pto_target
from tilelang.layout import make_ascend_major_mn_layout
import tilelang.testing


def _make_major_mn_kernel(transpose_copy: bool):
    b_shape = (32, 64) if transpose_copy else (64, 32)

    @T.prim_func
    def kernel(
        A: T.Tensor((32, 64), "bfloat16"),
        B: T.Tensor(b_shape, "bfloat16"),
        C: T.Tensor((32, 32), "float32"),
    ):
        with T.Kernel(1):
            a_l1 = T.alloc_l1((32, 64), "bfloat16")
            b_l1 = T.alloc_l1((64, 32), "bfloat16")
            a_l0 = T.alloc_l0a((32, 64), "bfloat16")
            b_l0 = T.alloc_l0b((64, 32), "bfloat16")
            acc = T.alloc_l0c((32, 32), "float32")
            T.annotate_layout({b_l1: make_ascend_major_mn_layout(b_l1)})
            T.copy(A, a_l1)
            T.copy(B, b_l1, transpose=transpose_copy)
            T.copy(a_l1, a_l0)
            T.copy(b_l1, b_l0)
            T.gemm(a_l0, b_l0, acc, transpose_A=False, transpose_B=False, clear_accum=True)
            T.copy(acc, C)

    return kernel


def test_gm_to_l1_major_mn_uses_dn2nz_without_transpose_and_nd2nz_with_transpose():
    with tilelang.tvm.target.Target("ascend"):
        src_no_trans = tilelang.lower(_make_major_mn_kernel(False), target="ascend").kernel_source
        src_trans = tilelang.lower(_make_major_mn_kernel(True), target="ascend").kernel_source

    b_lines_no_trans = [line for line in src_no_trans.splitlines() if "(&(B[0]))" in line]
    b_lines_trans = [line for line in src_trans.splitlines() if "(&(B[0]))" in line]
    assert len(b_lines_no_trans) == 1 and "asc_copy_gm2l1_dn2nz" in b_lines_no_trans[0]
    assert ", 32, 64, 0, 0)" in b_lines_no_trans[0]
    assert len(b_lines_trans) == 1 and "asc_copy_gm2l1_nd2nz" in b_lines_trans[0]
    assert ", 32, 64, 0, 0)" in b_lines_trans[0]


def test_gm_to_l1_major_mn_pto_fractal_mode():
    pytest.importorskip("ptodsl")
    pto_target = normalize_pto_target("pto")
    with pto_target:
        pto_no_trans = tilelang.lower(_make_major_mn_kernel(False), target=pto_target).kernel_source
        pto_trans = tilelang.lower(_make_major_mn_kernel(True), target=pto_target).kernel_source

    b_no_trans = [line for line in pto_no_trans.splitlines() if "(B," in line]
    b_trans = [line for line in pto_trans.splitlines() if "(B," in line]
    assert len(b_no_trans) == 1 and "FractalMode.DN2NZ" in b_no_trans[0]
    assert len(b_trans) == 1 and "FractalMode.ND2NZ" in b_trans[0]


if __name__ == "__main__":
    tilelang.testing.main()

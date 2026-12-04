"""Regression tests for Ascend L1 T.fill / T.clear default layout and fractal padding."""

import tilelang
import tilelang.ascend.language as T
from tilelang.ascend.target import normalize_ascend_target


def test_standalone_l1_clear_infers_free_major_k_layout():
    @T.prim_func
    def main(A: T.Tensor((16, 16), "float16")):
        with T.Kernel(1):
            a_l1 = T.alloc_l1((16, 16), "float16")
            T.clear(a_l1)

    target = normalize_ascend_target("ascend")
    with target:
        artifact = tilelang.lower(main, target=target, enable_device_compile=False)
    assert "asc_fill_l1" in artifact.kernel_source


def test_fractal_padded_c0_l1_clear_widens_to_padded_extent():
    @T.prim_func
    def main(C: T.Tensor((16, 16), "float32")):
        with T.Kernel(1):
            a_l1 = T.alloc_l1((16, 20), "float16")
            b_l1 = T.alloc_l1((16, 20), "float16")
            a_l0 = T.alloc_l0a((16, 20), "float16")
            b_l0 = T.alloc_l0b((16, 20), "float16")
            acc = T.alloc_l0c((16, 16), "float32")
            T.clear(a_l1)
            T.clear(b_l1)
            T.copy(a_l1, a_l0)
            T.copy(b_l1, b_l0)
            T.gemm(a_l0, b_l0, acc, transpose_B=True, clear_accum=True)
            T.copy(acc, C)

    target = normalize_ascend_target("ascend")
    with target:
        artifact = tilelang.lower(main, target=target, enable_device_compile=False)
    assert ".repeat = static_cast<uint64_t>(2)" in artifact.kernel_source


def test_fractal_padded_row16_l1_clear_covers_padded_rows():
    @T.prim_func
    def main(C: T.Tensor((20, 32), "float32")):
        with T.Kernel(1):
            a_l1 = T.alloc_l1((20, 32), "float16")
            b_l1 = T.alloc_l1((32, 32), "float16")
            a_l0 = T.alloc_l0a((20, 32), "float16")
            b_l0 = T.alloc_l0b((32, 32), "float16")
            acc = T.alloc_l0c((20, 32), "float32")
            T.clear(a_l1)
            T.clear(b_l1)
            T.copy(a_l1, a_l0)
            T.copy(b_l1, b_l0)
            T.gemm(a_l0, b_l0, acc, transpose_B=True, clear_accum=True)
            T.copy(acc, C)

    target = normalize_ascend_target("ascend")
    with target:
        artifact = tilelang.lower(main, target=target, enable_device_compile=False)
    fill_lines = [line for line in artifact.kernel_source.splitlines() if "asc_fill_l1" in line]
    assert len(fill_lines) == 2
    for line in fill_lines:
        assert ".blk_num = static_cast<uint64_t>(32)" in line
        assert ".dst_gap = static_cast<uint64_t>(0)" in line

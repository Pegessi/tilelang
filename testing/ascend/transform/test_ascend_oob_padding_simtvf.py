"""Regression tests ensuring AscendInsertOOBPadding does not clamp SIMT T.copy inside T.SimtVF."""

import tilelang
import tilelang.ascend.language as T
from tilelang.ascend.target import normalize_ascend_target


def test_simtvf_gm_to_ub_copy_preserves_zero_and_safe_value_padding():
    @T.prim_func
    def zero_pad_kernel(A: T.Tensor((100,), "float32"), B: T.Tensor((128,), "float32")):
        with T.Kernel(2) as bx:
            ub = T.alloc_shared((64,), "float32")
            with T.SimtVF(threads=64):
                T.copy(A[bx * 64 : (bx + 1) * 64], ub)
            T.copy(ub, B[bx * 64 : (bx + 1) * 64])

    @T.prim_func
    def safe_val_kernel(A: T.Tensor((100,), "float32"), B: T.Tensor((128,), "float32")):
        with T.Kernel(2) as bx:
            ub = T.alloc_shared((64,), "float32")
            T.annotate_safe_value({A: -1.0})
            with T.SimtVF(threads=64):
                T.copy(A[bx * 64 : (bx + 1) * 64], ub)
            T.copy(ub, B[bx * 64 : (bx + 1) * 64])

    target = normalize_ascend_target("ascend")
    with target:
        zero_art = tilelang.lower(zero_pad_kernel, target=target, enable_device_compile=False)
        safe_art = tilelang.lower(safe_val_kernel, target=target, enable_device_compile=False)

    assert "100 - (bx * 64)" not in zero_art.kernel_source
    assert "0x0p+0f" in zero_art.kernel_source
    assert "-0x1p+0f" in safe_art.kernel_source


def test_simtvf_2d_gm_to_ub_copy_avoids_clamped_extent_division_by_zero():
    @T.prim_func
    def simtvf_2d_tail(A: T.Tensor((3, 100), "float32"), B: T.Tensor((4, 128), "float32")):
        with T.Kernel(4) as bx:
            ub = T.alloc_shared((2, 64), "float32")
            with T.SimtVF(threads=64):
                T.copy(
                    A[(bx // 2) * 2 : (bx // 2 + 1) * 2, (bx % 2) * 64 : (bx % 2 + 1) * 64],
                    ub,
                )
            T.copy(
                ub,
                B[(bx // 2) * 2 : (bx // 2 + 1) * 2, (bx % 2) * 64 : (bx % 2 + 1) * 64],
            )

    target = normalize_ascend_target("ascend")
    with target:
        art = tilelang.lower(simtvf_2d_tail, target=target, enable_device_compile=False)

    assert "/ min(64," not in art.kernel_source

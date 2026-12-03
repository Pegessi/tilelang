"""Tests for multi-launch PTODSL compilation containing flat mixed Cube+Vector kernels."""

import shutil
import subprocess

import pytest

pytest.importorskip("ptodsl")
import tilelang
import tilelang.ascend.language as T
from tilelang.ascend.target import normalize_pto_target
from tilelang.contrib.pto_toolchain import compile_ptodsl_to_pto, parse_pto_kernel_names


def test_pto_multi_launch_vector_and_mixed_kernel_compiles(tmp_path):
    @T.prim_func
    def clear_then_mixed_gemm(
        a: T.Tensor((16, 32), T.bfloat16),
        b: T.Tensor((16, 32), T.bfloat16),
        c: T.Tensor((16, 16), T.float32),
    ):
        with T.Kernel(1), T.SimtVF(threads=16):
            for i in T.Parallel(16):
                c[i, 0] = 0.0

        with T.Kernel(1):
            acc = T.alloc_l0c((16, 16), T.float32)
            a_l1 = T.alloc_l1((16, 32), T.bfloat16)
            b_l1 = T.alloc_l1((16, 32), T.bfloat16)
            ub = T.alloc_shared((8, 16), T.float32)
            with T.Cube():
                T.copy(a, a_l1)
                T.copy(b, b_l1)
                T.ascend_set_flag("MTE2_MTE1", 0)
                T.ascend_wait_flag("MTE2_MTE1", 0)
                T.gemm(a_l1, b_l1, acc, transpose_B=True, clear_accum=True)
                T.ascend_set_flag("M_FIX", 0)
                T.ascend_wait_flag("M_FIX", 0)
                T.dual_copy(acc, ub)
                T.ascend_cross_core_set_flag(4, "PIPE_FIX", 6)
                T.ascend_cross_core_set_flag(4, "PIPE_FIX", 22)
            with T.Vector() as sid:
                T.ascend_cross_core_wait_flag(4, "PIPE_MTE3", 6)
                T.copy(ub, c[sid * 8 : (sid + 1) * 8, :])

    target = normalize_pto_target("pto")
    with target, tilelang.tvm.transform.PassContext(config={tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False}):
        source = tilelang.lower(clear_then_mixed_gemm, target=target).kernel_source

    names = parse_pto_kernel_names(source)
    assert len(names) == 2
    src_file = tmp_path / "multi_mixed.py"
    pto_file = tmp_path / "multi_mixed.pto"
    compile_ptodsl_to_pto(source, names, src_file, pto_file)
    mlir = pto_file.read_text(encoding="utf-8")
    assert names[0] in mlir and names[1] in mlir
    if shutil.which("ptoas"):
        vpto_file = tmp_path / "multi_mixed.vpto"
        subprocess.run(
            ["ptoas", "--pto-arch=a5", "--pto-backend=vpto", "--emit-vpto", str(pto_file), "-o", str(vpto_file)],
            check=True,
        )


def test_pto_multi_launch_two_mixed_kernels_compiles(tmp_path):
    @T.prim_func
    def two_mixed_gemms(
        a: T.Tensor((16, 32), T.bfloat16),
        b: T.Tensor((16, 32), T.bfloat16),
        c: T.Tensor((16, 16), T.float32),
    ):
        with T.Kernel(1):
            acc = T.alloc_l0c((16, 16), T.float32)
            a_l1 = T.alloc_l1((16, 32), T.bfloat16)
            b_l1 = T.alloc_l1((16, 32), T.bfloat16)
            ub = T.alloc_shared((8, 16), T.float32)
            with T.Cube():
                T.copy(a, a_l1)
                T.copy(b, b_l1)
                T.ascend_set_flag("MTE2_MTE1", 0)
                T.ascend_wait_flag("MTE2_MTE1", 0)
                T.gemm(a_l1, b_l1, acc, transpose_B=True, clear_accum=True)
                T.ascend_set_flag("M_FIX", 0)
                T.ascend_wait_flag("M_FIX", 0)
                T.dual_copy(acc, ub)
                T.ascend_cross_core_set_flag(4, "PIPE_FIX", 6)
                T.ascend_cross_core_set_flag(4, "PIPE_FIX", 22)
            with T.Vector() as sid:
                T.ascend_cross_core_wait_flag(4, "PIPE_MTE3", 6)
                T.copy(ub, c[sid * 8 : (sid + 1) * 8, :])

        with T.Kernel(1):
            acc2 = T.alloc_l0c((16, 16), T.float32)
            a2_l1 = T.alloc_l1((16, 32), T.bfloat16)
            b2_l1 = T.alloc_l1((16, 32), T.bfloat16)
            ub2 = T.alloc_shared((8, 16), T.float32)
            with T.Cube():
                T.copy(a, a2_l1)
                T.copy(b, b2_l1)
                T.ascend_set_flag("MTE2_MTE1", 0)
                T.ascend_wait_flag("MTE2_MTE1", 0)
                T.gemm(a2_l1, b2_l1, acc2, transpose_B=True, clear_accum=True)
                T.ascend_set_flag("M_FIX", 0)
                T.ascend_wait_flag("M_FIX", 0)
                T.dual_copy(acc2, ub2)
                T.ascend_cross_core_set_flag(4, "PIPE_FIX", 6)
                T.ascend_cross_core_set_flag(4, "PIPE_FIX", 22)
            with T.Vector() as sid:
                T.ascend_cross_core_wait_flag(4, "PIPE_MTE3", 6)
                T.copy(ub2, c[sid * 8 : (sid + 1) * 8, :])

    target = normalize_pto_target("pto")
    with target, tilelang.tvm.transform.PassContext(config={tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False}):
        source = tilelang.lower(two_mixed_gemms, target=target).kernel_source

    names = parse_pto_kernel_names(source)
    assert len(names) == 2
    src_file = tmp_path / "two_mixed.py"
    pto_file = tmp_path / "two_mixed.pto"
    compile_ptodsl_to_pto(source, names, src_file, pto_file)
    mlir = pto_file.read_text(encoding="utf-8")
    assert names[0] in mlir and names[1] in mlir
    if shutil.which("ptoas"):
        vpto_file = tmp_path / "two_mixed.vpto"
        subprocess.run(
            ["ptoas", "--pto-arch=a5", "--pto-backend=vpto", "--emit-vpto", str(pto_file), "-o", str(vpto_file)],
            check=True,
        )

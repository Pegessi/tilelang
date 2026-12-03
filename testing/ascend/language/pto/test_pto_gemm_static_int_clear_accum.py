"""Tests for static Python int clear_accum in PTOGemmL1Template."""

import pytest

pytest.importorskip("ptodsl")
from ptodsl import pto
from tilelang.contrib.pto_toolchain import compile_ptodsl_to_pto
from tilelang.contrib.ptodsl.gemm import PTOBlockscaledGemmL1Template, PTOGemmL1Template


@pytest.mark.parametrize("clear_accum", [1, 0])
def test_pto_gemm_l1_template_accepts_static_int_clear_accum(clear_accum, tmp_path):
    source = f"""
from ptodsl import pto
from tilelang.contrib.ptodsl.gemm import PTOGemmL1Template

tmpl = PTOGemmL1Template(16, 16, 16, 16, 1, 16, 1, 256, 256)

@pto.jit(name="gemm_int_clear", kernel_kind="cube", target="a5", mode="explicit")
def gemm_int_clear(A: pto.ptr(pto.bf16, "gm")):
    pto.init_core()
    a_l1 = pto.castptr(pto.const(0, dtype=pto.i64), pto.ptr(pto.bf16, "mat"))
    b_l1 = pto.castptr(pto.const(512, dtype=pto.i64), pto.ptr(pto.bf16, "mat"))
    a_l0 = pto.castptr(pto.const(0, dtype=pto.i64), pto.ptr(pto.bf16, "left"))
    b_l0 = pto.castptr(pto.const(0, dtype=pto.i64), pto.ptr(pto.bf16, "right"))
    acc = pto.castptr(pto.const(0, dtype=pto.i64), pto.ptr(pto.f32, "acc"))
    tmpl.run_l1_tile(a_l1, b_l1, a_l0, b_l0, acc, clear_accum={clear_accum}, unit_flag_ctrl=0)
"""
    src_file = tmp_path / "gemm_ptodsl.py"
    pto_file = tmp_path / "gemm.pto"
    compile_ptodsl_to_pto(source, ["gemm_int_clear"], src_file, pto_file)
    mlir = pto_file.read_text(encoding="utf-8")
    if clear_accum:
        assert "pto.mad " in mlir and "pto.mad_acc" not in mlir
    else:
        assert "pto.mad_acc" in mlir


def test_pto_blockscaled_gemm_l1_template_accepts_static_int_clear_accum(tmp_path):
    source = """
from ptodsl import pto
from tilelang.contrib.ptodsl.gemm import PTOBlockscaledGemmL1Template

tmpl = PTOBlockscaledGemmL1Template(16, 16, 64, 64, 1, 32, 2, 1024, 1024, 1)

@pto.jit(name="mx_gemm_int_clear", kernel_kind="cube", target="a5", mode="explicit")
def mx_gemm_int_clear(A: pto.ptr(pto.f8e4m3, "gm")):
    pto.init_core()
    a_l1 = pto.castptr(pto.const(0, dtype=pto.i64), pto.ptr(pto.f8e4m3, "mat"))
    b_l1 = pto.castptr(pto.const(2048, dtype=pto.i64), pto.ptr(pto.f8e4m3, "mat"))
    sfa = pto.castptr(pto.const(4096, dtype=pto.i64), pto.ptr(pto.f8e8m0, "mat"))
    sfb = pto.castptr(pto.const(4608, dtype=pto.i64), pto.ptr(pto.f8e8m0, "mat"))
    a_l0 = pto.castptr(pto.const(0, dtype=pto.i64), pto.ptr(pto.f8e4m3, "left"))
    b_l0 = pto.castptr(pto.const(0, dtype=pto.i64), pto.ptr(pto.f8e4m3, "right"))
    acc = pto.castptr(pto.const(0, dtype=pto.i64), pto.ptr(pto.f32, "acc"))
    tmpl.run_l1_tile(a_l1, b_l1, sfa, sfb, a_l0, b_l0, acc, sf_k_offset=0, clear_accum=1, unit_flag_ctrl=0)
"""
    _ = (pto, PTOGemmL1Template, PTOBlockscaledGemmL1Template)
    src_file = tmp_path / "mx_gemm_ptodsl.py"
    pto_file = tmp_path / "mx_gemm.pto"
    compile_ptodsl_to_pto(source, ["mx_gemm_int_clear"], src_file, pto_file)
    assert pto_file.read_text(encoding="utf-8").strip()

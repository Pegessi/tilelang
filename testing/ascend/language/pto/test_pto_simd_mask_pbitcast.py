"""Tests for pto.pbitcast mask adaptation on binary, vector-scalar, and merging SIMD ops."""

import shutil
import subprocess

import pytest

import tilelang
import tilelang.ascend.language as T
from tilelang.ascend.language import simd as S


def _compile_pto_and_verify_if_available(source: str, tmp_path) -> None:
    pytest.importorskip("ptodsl")
    from tilelang.contrib.pto_toolchain import compile_ptodsl_to_pto, parse_pto_kernel_names

    pto_path = tmp_path / "kernel.pto"
    compile_ptodsl_to_pto(source, parse_pto_kernel_names(source), tmp_path / "kernel.py", pto_path)
    assert pto_path.read_text(encoding="utf-8").strip()
    if shutil.which("ptoas") and shutil.which("bisheng"):
        obj_path = tmp_path / "kernel.o"
        subprocess.run(
            ["ptoas", "--pto-arch=a5", "--pto-backend=vpto", str(pto_path), "-o", str(obj_path)],
            check=True,
        )


def test_pto_simd_binary_scalar_and_merging_adapt_mask_width(tmp_path):
    @T.prim_func
    def main(
        A: T.Tensor((64,), "float32"),
        B: T.Tensor((64,), "float32"),
        Out: T.Tensor((64,), "float32"),
    ):
        with T.Kernel(1):
            a_ub = T.alloc_shared((64,), "float32")
            b_ub = T.alloc_shared((64,), "float32")
            o_ub = T.alloc_shared((64,), "float32")
            T.copy(A, a_ub)
            T.copy(B, b_ub)
            with T.SimdVF():
                m8 = S.pset(8)
                va = S.vld(a_ub[0])
                vb = S.vld(b_ub[0])
                acc = S.alloc_var("float32")
                acc = S.vadd(va, vb, m8)
                acc = S.vadds(acc, T.float32(1.0), m8, mode="MODE_MERGING")
                acc = S.vdiv(acc, vb, m8, precision="exact")
                S.vsts(o_ub[0], acc, S.pset(32), dist="NORM_B32")
            T.copy(o_ub, Out)

    source = tilelang.lower(main, target="pto", enable_device_compile=False).kernel_source
    assert source.count('pto.pbitcast(pto.pset_b8("PAT_ALL"), pto.mask_type("b32"))') == 4
    _compile_pto_and_verify_if_available(source, tmp_path)


if __name__ == "__main__":
    tilelang.testing.main()

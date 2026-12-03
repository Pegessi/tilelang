"""Tests for Ascend and PTO KernelCache key completeness across postproc callbacks and toolchain options."""

import shutil

import pytest
import tvm_ffi

import tilelang.ascend.language as T
from tilelang.ascend.callback import register_ascend_postproc
from tilelang.ascend.kernel_cache import AscendTVMFFIKernelCache
from tilelang.contrib import bisheng, pto_toolchain
from tilelang.env import env
import tilelang.testing


def _sample_func():
    @T.prim_func
    def main(x: T.Tensor((16,), T.float32), y: T.Tensor((16,), T.float32)):
        with T.Kernel(1), T.SimtVF(threads=16):
            for i in T.Parallel(16):
                y[i] = x[i] + 1.0

    return main


def test_kernel_cache_key_changes_with_ascend_postproc_callback():
    fn = _sample_func()
    cache = AscendTVMFFIKernelCache()
    tvm_ffi.remove_global_func("tilelang_callback_ascend_postproc")
    try:
        key_clean = cache._generate_key(fn, out_idx=[1], execution_backend="tvm_ffi", args=(), target="ascend")

        register_ascend_postproc(lambda code, target: code.replace("+ 1", "+ 2"), override=True)
        key_cb1 = cache._generate_key(fn, out_idx=[1], execution_backend="tvm_ffi", args=(), target="ascend")

        register_ascend_postproc(lambda code, target: code.replace("+ 1", "+ 3"), override=True)
        key_cb2 = cache._generate_key(fn, out_idx=[1], execution_backend="tvm_ffi", args=(), target="ascend")

        assert key_clean != key_cb1
        assert key_cb1 != key_cb2
    finally:
        tvm_ffi.remove_global_func("tilelang_callback_ascend_postproc")


def test_bisheng_and_pto_toolchain_stamps_track_template_path_and_pto_flags(monkeypatch, tmp_path):
    if shutil.which("bisheng") is None:
        monkeypatch.setattr(bisheng, "get_bisheng_version", lambda: "clang version 19.0.0")

    alt_tpl = tmp_path / "custom_templates"
    alt_tpl.mkdir()
    stamp_default = bisheng.toolchain_stamp()
    monkeypatch.setattr(env, "TILELANG_TEMPLATE_PATH", str(alt_tpl))
    stamp_alt = bisheng.toolchain_stamp()
    assert stamp_default["template_path"] != stamp_alt["template_path"]

    if shutil.which("ptoas") is None:
        pytest.skip("ptoas required for pto_toolchain.toolchain_stamp()")

    monkeypatch.setenv("PTO_FLAGS", "--enable-insert-sync")
    pto_s1 = pto_toolchain.toolchain_stamp()
    monkeypatch.setenv("PTO_FLAGS", "--disable-infer-layout")
    pto_s2 = pto_toolchain.toolchain_stamp()
    assert pto_s1["pto_flags"] != pto_s2["pto_flags"]
    assert "ptodsl" in pto_s1


if __name__ == "__main__":
    tilelang.testing.main()

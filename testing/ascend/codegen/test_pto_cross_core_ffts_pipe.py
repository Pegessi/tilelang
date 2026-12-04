"""Tests for PTODSL FFTS cross-core flag pipe name normalization."""

from pathlib import Path
import tempfile
import pytest

import tilelang
import tilelang.ascend.language as T
from tilelang.ascend.target import normalize_pto_target
from tilelang.contrib.pto_toolchain import compile_ptodsl_to_pto, parse_pto_kernel_names
from tilelang.contrib.ptodsl.sync import _normalize_ffts_pipe
import tilelang.testing


@pytest.mark.parametrize("mode_id", [1, 2])
@pytest.mark.parametrize("pipe", ["MTE3", "PIPE_MTE3", "V", "PIPE_V"])
def test_pto_cross_core_ffts_accepts_short_and_prefixed_pipe_names(mode_id: int, pipe: str):
    pytest.importorskip("ptodsl")
    pytest.importorskip("ptoas")

    @T.prim_func
    def pto_ffts_sync(A: T.Tensor((64,), "float32")):
        with T.Kernel(2):
            T.ascend_cross_core_set_flag(mode_id, pipe, 0)
            T.ascend_cross_core_wait_flag(mode_id, pipe, 0)

    target = normalize_pto_target("pto")
    with target:
        src = tilelang.lower(pto_ffts_sync, target=target).kernel_source
    with tempfile.TemporaryDirectory() as tmpdir:
        pto_path = Path(tmpdir) / "kernel.pto"
        compile_ptodsl_to_pto(src, parse_pto_kernel_names(src), Path(tmpdir) / "kernel.py", pto_path)
        mlir_text = pto_path.read_text()
    assert "pto.sync.set" in mlir_text
    assert "pto.sync.wait" in mlir_text


def test_normalize_ffts_pipe_covers_all_short_pipes():
    for short in ("S", "V", "M", "MTE1", "MTE2", "MTE3", "FIX", "ALL"):
        assert _normalize_ffts_pipe(short) == f"PIPE_{short}"
        assert _normalize_ffts_pipe(f"PIPE_{short}") == f"PIPE_{short}"


if __name__ == "__main__":
    tilelang.testing.main()

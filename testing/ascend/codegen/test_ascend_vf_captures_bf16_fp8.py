"""Tests for CodeGenTileLangAscend::CollectVFCaptures accepting scalar bfloat16 and FP8 captures."""

import pytest

import tilelang
import tilelang.ascend.language as T
import tilelang.testing


@pytest.mark.parametrize("dtype", ["bfloat16", "float8_e5m2"])
def test_ascend_simtvf_captures_scalar_bfloat16_and_fp8(dtype: str):
    @T.prim_func
    def kernel(
        A: T.Tensor((32,), dtype),
        S: T.Tensor((1,), dtype),
        Out: T.Tensor((32,), "float32"),
    ):
        with T.Kernel(1):
            scale = S[0]
            with T.SimtVF(threads=32):
                tx = T.get_thread_binding(0)
                Out[tx] = T.cast(A[tx], "float32") * T.cast(scale, "float32")

    with tilelang.tvm.target.Target("ascend"):
        src = tilelang.lower(kernel, target="ascend").kernel_source
    assert "scale" in src


if __name__ == "__main__":
    tilelang.testing.main()

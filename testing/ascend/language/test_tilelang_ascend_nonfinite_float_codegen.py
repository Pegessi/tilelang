"""Regression tests for non-finite FloatImm codegen in CodeGenTileLangAscend."""

import pytest

import tilelang
import tilelang.ascend.language as T
from tvm import tirx


def test_fp16_bf16_fp32_nonfinite_constants_emit_matching_typed_limits():
    @T.prim_func
    def write_nonfinite(
        Out16: T.Tensor((4,), "float16"),
        OutBf16: T.Tensor((4,), "bfloat16"),
        Out32: T.Tensor((4,), "float32"),
    ):
        with T.Kernel(1):
            Out16[0] = tirx.FloatImm("float16", float("inf"))
            Out16[1] = tirx.FloatImm("float16", float("-inf"))
            Out16[2] = tirx.FloatImm("float16", float("nan"))
            OutBf16[0] = tirx.FloatImm("bfloat16", float("inf"))
            OutBf16[1] = tirx.FloatImm("bfloat16", float("-inf"))
            OutBf16[2] = tirx.FloatImm("bfloat16", float("nan"))
            Out32[0] = tirx.FloatImm("float32", float("inf"))
            Out32[1] = tirx.FloatImm("float32", float("-inf"))
            Out32[2] = tirx.FloatImm("float32", float("nan"))

    src = tilelang.lower(write_nonfinite, target="ascend").kernel_source
    assert "((__gm__ half*)Out16 + 0), tl::limits::kHalfInf" in src
    assert "((__gm__ half*)Out16 + 1), tl::limits::kHalfNInf" in src
    assert "((__gm__ half*)Out16 + 2), tl::limits::kHalfNaN" in src
    assert "((__gm__ bfloat16_t*)OutBf16 + 0), tl::limits::kBf16Inf" in src
    assert "((__gm__ bfloat16_t*)OutBf16 + 1), tl::limits::kBf16NInf" in src
    assert "((__gm__ bfloat16_t*)OutBf16 + 2), tl::limits::kBf16NaN" in src
    assert "((__gm__ float*)Out32 + 0), tl::limits::kFloatInf" in src
    assert "((__gm__ float*)Out32 + 1), tl::limits::kFloatNInf" in src
    assert "((__gm__ float*)Out32 + 2), tl::limits::kFloatNaN" in src


@pytest.mark.parametrize("dtype,cxx_type", [("float8_e5m2", "fp8_e5_t"), ("float8_e4m3fn", "fp8_e4_t")])
def test_fp8_nonfinite_constants_avoid_undeclared_inff_nanf_tokens(dtype, cxx_type):
    @T.prim_func
    def write_fp8_nonfinite(Out: T.Tensor((4,), dtype)):
        with T.Kernel(1):
            Out[0] = tirx.FloatImm(dtype, float("inf"))
            Out[1] = tirx.FloatImm(dtype, float("-inf"))
            Out[2] = tirx.FloatImm(dtype, float("nan"))
            Out[3] = tirx.FloatImm(dtype, 1.0)

    src = tilelang.lower(write_fp8_nonfinite, target="ascend").kernel_source
    assert f"{cxx_type}(tl::limits::kFloatInf)" in src
    assert f"{cxx_type}(tl::limits::kFloatNInf)" in src
    assert f"{cxx_type}(tl::limits::kFloatNaN)" in src
    assert "inff" not in src
    assert "nanf" not in src

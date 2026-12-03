"""Regression tests for tirx.* op and attribute recognition on Ascend."""

import pytest

import tilelang
import tilelang.ascend.language as T
from tilelang import tvm
from tilelang.jit.adapter.pto.wrapper import TLPTOSourceWrapper


@pytest.mark.parametrize(
    ("op_fn", "expected_simd_call"),
    [
        (lambda x: T.exp(x), "simd_inst::vexp("),
        (lambda x: T.log(x), "simd_inst::vln("),
        (lambda x: T.sqrt(x), "simd_inst::vsqrt("),
        (lambda x: T.abs(x), "simd_inst::vabs("),
    ],
)
def test_simdvf_parallel_lowers_tirx_unary_math_intrinsics(op_fn, expected_simd_call):
    with tvm.target.Target("ascend"):

        @T.prim_func
        def kernel(A: T.Tensor((64,), "float32"), Out: T.Tensor((64,), "float32")):
            with T.Kernel(1):
                ub_in = T.alloc_shared((64,), "float32")
                ub_out = T.alloc_shared((64,), "float32")
                T.copy(A, ub_in)
                with T.SimdVF():
                    for i in T.Parallel(64):
                        ub_out[i] = op_fn(ub_in[i])
                T.copy(ub_out, Out)

        source = tilelang.lower(kernel, target="ascend").kernel_source

    assert expected_simd_call in source


def test_pto_wrapper_selects_entry_func_marked_with_tirx_is_global_func():
    tirx = tvm.tirx
    helper = tirx.PrimFunc([], tirx.Evaluate(0)).with_attr("global_symbol", "helper_fn")
    entry = tirx.PrimFunc([], tirx.Evaluate(0)).with_attr("global_symbol", "custom_entry").with_attr("tirx.is_global_func", True)
    mod = tvm.IRModule({"helper_fn": helper, "custom_entry": entry})
    selected = TLPTOSourceWrapper._select_scheduled_entry_func(mod)
    assert selected.attrs["global_symbol"] == "custom_entry"


if __name__ == "__main__":
    tilelang.testing.main()

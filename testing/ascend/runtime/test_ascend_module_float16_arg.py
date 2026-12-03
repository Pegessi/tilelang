"""Tests for AscendModuleNode::GetFunction supporting scalar float16 kernel arguments."""

import pytest
import tvm_ffi

import tilelang
import tilelang.ascend.language as T
from tilelang import tvm
import tilelang.testing


def test_ascend_module_get_function_accepts_scalar_float16_argument():
    create_mod = tvm_ffi.get_global_func("tl.ascend.ModuleCreate")
    fi = tvm.ir.make_node(
        "runtime.FunctionInfo",
        name="scale_fp16_kernel",
        arg_types=[tvm.DataType("handle"), tvm.DataType("float16"), tvm.DataType("int32")],
        launch_param_tags=[],
        arg_extra_tags=[],
    )
    mod = create_mod(b"\x7fELF", "aibin", {"scale_fp16_kernel": fi}, {})
    fn = mod.get_function("scale_fp16_kernel")
    assert fn is not None


def test_ascend_module_get_function_still_rejects_vector_float16_argument():
    create_mod = tvm_ffi.get_global_func("tl.ascend.ModuleCreate")
    fi = tvm.ir.make_node(
        "runtime.FunctionInfo",
        name="bad_vec_fp16_kernel",
        arg_types=[tvm.DataType("float16x4")],
        launch_param_tags=[],
        arg_extra_tags=[],
    )
    mod = create_mod(b"\x7fELF", "aibin", {"bad_vec_fp16_kernel": fi}, {})
    with pytest.raises(RuntimeError, match="only supports scalar kernel arguments"):
        mod.get_function("bad_vec_fp16_kernel")


def test_scalar_float16_kernel_lowers_cleanly():
    @T.prim_func
    def scale_fp16(out: T.Tensor((128,), T.float16), alpha: T.float16):
        with T.Kernel(1), T.SimtVF(threads=128):
            for idx in T.Parallel(128):
                out[idx] = alpha

    with tvm.target.Target("ascend"):
        artifact = tilelang.lower(scale_fp16, target="ascend")
    assert "half alpha" in artifact.kernel_source


if __name__ == "__main__":
    tilelang.testing.main()

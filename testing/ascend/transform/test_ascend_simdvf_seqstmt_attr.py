"""Regression test for per-statement AttrStmt stripping in AscendSimdVFLowerParallel."""

import tilelang
import tilelang.ascend.language as T
from tilelang import tvm


def test_simdvf_parallel_vectorizes_multi_statement_attr_wrapped_stores():
    @T.prim_func
    def kernel(
        A: T.Tensor((64,), "float32"),
        Out0: T.Tensor((64,), "float32"),
        Out1: T.Tensor((64,), "float32"),
    ):
        with T.Kernel(1):
            ub_in = T.alloc_shared((64,), "float32")
            ub_out0 = T.alloc_shared((64,), "float32")
            ub_out1 = T.alloc_shared((64,), "float32")
            T.copy(A, ub_in)
            with T.SimdVF():
                acc0 = T.alloc_reducer((64,), "float32", op="sum")
                acc1 = T.alloc_reducer((64,), "float32", op="sum")
                T.reducer_init(acc0)
                T.reducer_init(acc1)
                for i in T.Parallel(64):
                    T.reducer_update(acc0[i], ub_in[i])
                    T.reducer_update(acc1[i], ub_in[i])
                T.finalize_reducer(acc0, ub_out0)
                T.finalize_reducer(acc1, ub_out1)
            T.copy(ub_out0, Out0)
            T.copy(ub_out1, Out1)

    with (
        tvm.target.Target("ascend"),
        tilelang.transform.PassContext(config={"tl.reducer_force_baseline": True}),
    ):
        source = tilelang.lower(kernel, target="ascend").kernel_source

    assert "simd_inst::vadd(" in source
    assert "for (int32_t i = 0; i < 64; ++i)" not in source


if __name__ == "__main__":
    tilelang.testing.main()

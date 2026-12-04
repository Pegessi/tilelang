"""Regression tests ensuring RewriteFp4ToFp4x2 leaves byte-backed FP4 T.view accesses untouched."""

import tilelang
import tilelang.ascend.language as T
from tilelang import tvm
from tilelang.ascend import transform
from tvm import tirx


def test_byte_backed_fp4_view_even_offset_unchanged_with_unrelated_fp4_buffer():
    @T.prim_func
    def solo_view(A: T.Tensor((64,), "int8"), Out: T.Tensor((64,), "int8")):
        with T.Kernel(1):
            V = T.view(A, shape=(128,), dtype="float4_e2m1fn")
            W = T.view(Out, shape=(128,), dtype="float4_e2m1fn")
            W[0] = V[2]

    @T.prim_func
    def view_with_fp4_ub(A: T.Tensor((64,), "int8"), Out: T.Tensor((64,), "int8")):
        with T.Kernel(1):
            B = T.alloc_shared((128,), "float4_e2m1fn")
            T.evaluate(T.call_extern("int32", "keep", T.access_ptr(B, "r")))
            V = T.view(A, shape=(128,), dtype="float4_e2m1fn")
            W = T.view(Out, shape=(128,), dtype="float4_e2m1fn")
            W[0] = V[2]

    src_solo = tilelang.lower(solo_view, target="ascend").kernel_source
    src_with_ub = tilelang.lower(view_with_fp4_ub, target="ascend").kernel_source

    assert "((__gm__ float4_e2m1x2_t*)V)[2]" in src_solo
    assert "((__gm__ float4_e2m1x2_t*)V)[2]" in src_with_ub
    assert "((__gm__ float4_e2m1x2_t*)V)[1]" not in src_with_ub


def test_byte_backed_fp4_view_odd_offset_does_not_crash_with_unrelated_fp4_buffer():
    @T.prim_func
    def view_odd_with_fp4_ub(A: T.Tensor((64,), "int8"), Out: T.Tensor((64,), "int8")):
        with T.Kernel(1):
            B = T.alloc_shared((128,), "float4_e2m1fn")
            T.evaluate(T.call_extern("int32", "keep", T.access_ptr(B, "r")))
            V = T.view(A, shape=(128,), dtype="float4_e2m1fn")
            W = T.view(Out, shape=(128,), dtype="float4_e2m1fn")
            W[1] = V[1]

    src = tilelang.lower(view_odd_with_fp4_ub, target="ascend").kernel_source
    assert "((__gm__ float4_e2m1x2_t*)V)[1]" in src
    assert "((__gm__ float4_e2m1x2_t*)W + 1)" in src


def test_decl_buffer_over_int8_storage_does_not_taint_fp4_vars():
    raw = tirx.decl_buffer((64,), "int8", name="raw", scope="shared")
    view = tirx.decl_buffer((128,), "float4_e2m1fn", name="view", data=raw.data)
    out = tirx.decl_buffer((4,), "float4_e2m1fn", name="out", scope="shared")

    body = tirx.SeqStmt(
        [
            tirx.AllocBuffer(raw),
            tirx.AllocBuffer(out),
            tirx.DeclBuffer(view),
            tirx.Evaluate(view.access_ptr("r", offset=32, extent=16)),
            tirx.Evaluate(out.access_ptr("w", offset=2, extent=2)),
        ]
    )
    func = tirx.PrimFunc([], body).with_attr({"global_symbol": "main", "target": tvm.target.Target("ascend")})

    rewritten = transform.RewriteFp4ToFp4x2()(tvm.IRModule({"main": func}))["main"]
    analyzer = tvm.arith.Analyzer()
    view_ptr = rewritten.body[3].value
    out_ptr = rewritten.body[4].value
    assert int(analyzer.simplify(view_ptr.args[2])) == 32
    assert int(analyzer.simplify(view_ptr.args[3])) == 16
    assert int(analyzer.simplify(out_ptr.args[2])) == 1
    assert int(analyzer.simplify(out_ptr.args[3])) == 1

"""Tests for LegalizeSimdMerging handling Ramp-indexed local.fragment slices and rejecting non-register scopes."""

import pytest

from testing.ascend._ir import calls
from tilelang import tvm
from tilelang.ascend import transform
import tilelang.ascend.language as T
import tilelang.testing
from tvm import tirx


def test_legalize_simd_merging_accepts_ramp_indexed_local_fragment():
    @T.prim_func
    def frag_slice_merging(A: T.Tensor((64,), "float32"), B: T.Tensor((64,), "float32")):
        with T.Kernel(1):
            a_ub = T.alloc_shared((64,), "float32")
            T.copy(A, a_ub)
            with T.SimdVF():
                mask = T.simd.pset(32, "PAT_VL8")
                full = T.simd.pset(32)
                src = T.simd.vld(a_ub[0])
                frag = T.alloc_fragment((64,), "float32")
                frag[0:64] = src
                frag[0:64] = T.simd.vadds(src, T.float32(1), mask, mode="MODE_MERGING")
                T.simd.vsts(a_ub[0], frag[0:64], full)
            T.copy(a_ub, B)

    mod = tvm.IRModule.from_expr(frag_slice_merging.with_attr("global_symbol", "main"))
    after = transform.LegalizeSimdMerging()(mod)
    (call,) = calls(after, "tl.simd.vadds")
    assert call.args[0].op.name == "tl.access_ptr"
    assert int(call.args[0].args[2]) == 3


def test_legalize_simd_merging_rejects_shared_ub_destination():
    ub_vec = tirx.decl_buffer((1,), "float32x64", name="ub_vec", scope="shared.dyn")
    src = tirx.Var("src", "float32x64")
    mask = tirx.Var("mask", "boolx64")
    call = tirx.Call(
        "float32x64",
        tvm.ir.Op.get("tl.simd.vadds"),
        [src, tirx.FloatImm("float32", 1.0), mask, tirx.StringImm("MODE_MERGING")],
    )
    body = tirx.SeqStmt([tirx.AllocBuffer(ub_vec), tirx.BufferStore(ub_vec, call, [0])])
    mod = tvm.IRModule({"main": tirx.PrimFunc([src, mask], body)})
    with pytest.raises(ValueError, match="MODE_MERGING destination must be a mutable local/SIMD register"):
        transform.LegalizeSimdMerging()(mod)


if __name__ == "__main__":
    tilelang.testing.main()

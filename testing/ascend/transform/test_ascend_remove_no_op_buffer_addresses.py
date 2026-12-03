"""Tests for AscendRemoveNoOp cleaning pruned AllocBuffer storages from tl.ascend_buffer_addresses."""

import pytest

from tilelang import tvm
from tilelang.ascend import transform
import tilelang.testing
from tvm import tirx


def test_remove_no_op_erases_alloc_buffer_pruned_inside_zero_trip_loop_and_skip_region():
    ptr_ty = tvm.ir.PointerType(tvm.ir.PrimType("float32"), "shared.dyn")
    live_var = tirx.Var("live", ptr_ty)
    loop_pruned_var = tirx.Var("loop_pruned", ptr_ty)
    skip_pruned_var = tirx.Var("skip_pruned", ptr_ty)
    live_buf = tirx.decl_buffer((16,), "float32", data=live_var, scope="shared.dyn")
    loop_pruned_buf = tirx.decl_buffer((16,), "float32", data=loop_pruned_var, scope="shared.dyn")
    skip_pruned_buf = tirx.decl_buffer((16,), "float32", data=skip_pruned_var, scope="shared.dyn")

    i = tirx.Var("i", "int32")
    dead_loop = tirx.For(
        i,
        0,
        0,
        tirx.ForKind.SERIAL,
        tirx.SeqStmt(
            [
                tirx.AllocBuffer(loop_pruned_buf),
                tirx.BufferStore(loop_pruned_buf, tirx.FloatImm("float32", 1.0), [i]),
            ]
        ),
    )
    skip_region = tirx.AttrStmt(
        tirx.IntImm("int32", 0),
        "pragma_debug_skip_region",
        0,
        tirx.SeqStmt(
            [
                tirx.AllocBuffer(skip_pruned_buf),
                tirx.BufferStore(skip_pruned_buf, tirx.FloatImm("float32", 3.0), [0]),
            ]
        ),
    )
    body = tirx.SeqStmt(
        [
            tirx.AllocBuffer(live_buf),
            tirx.BufferStore(live_buf, tirx.FloatImm("float32", 2.0), [0]),
            dead_loop,
            skip_region,
        ]
    )
    body = tirx.AttrStmt(
        tvm.runtime.convert({live_var: 0, loop_pruned_var: 64, skip_pruned_var: 128}),
        "tl.ascend_buffer_addresses",
        0,
        body,
    )
    body = tirx.AttrStmt(
        tvm.runtime.convert(
            {
                live_var: [loop_pruned_var, skip_pruned_var],
                loop_pruned_var: [live_var, skip_pruned_var],
                skip_pruned_var: [live_var, loop_pruned_var],
            }
        ),
        "tl.buffer_alias_map",
        0,
        body,
    )
    mod = tvm.IRModule.from_expr(tirx.PrimFunc([], body))
    mod = transform.AscendRemoveNoOp()(mod)
    mod = transform.MergeUBAllocations()(mod)
    ir_text = str(mod)
    assert "loop_pruned" not in ir_text
    assert "skip_pruned" not in ir_text
    assert "tl.ascend_buffer_addresses" not in ir_text


def test_remove_no_op_keeps_genuinely_unknown_storage_for_allocator_validation():
    ptr_ty = tvm.ir.PointerType(tvm.ir.PrimType("float32"), "shared.dyn")
    live_var = tirx.Var("live", ptr_ty)
    ghost_var = tirx.Var("ghost", ptr_ty)
    live_buf = tirx.decl_buffer((16,), "float32", data=live_var, scope="shared.dyn")

    body = tirx.SeqStmt(
        [
            tirx.AllocBuffer(live_buf),
            tirx.BufferStore(live_buf, tirx.FloatImm("float32", 2.0), [0]),
        ]
    )
    body = tirx.AttrStmt(
        tvm.runtime.convert({live_var: 0, ghost_var: 64}),
        "tl.ascend_buffer_addresses",
        0,
        body,
    )
    body = tirx.AttrStmt(
        tvm.runtime.convert({live_var: [ghost_var], ghost_var: [live_var]}),
        "tl.buffer_alias_map",
        0,
        body,
    )
    mod = tvm.IRModule.from_expr(tirx.PrimFunc([], body))
    mod = transform.AscendRemoveNoOp()(mod)
    with pytest.raises(tvm.error.InternalError, match="references unknown allocation"):
        transform.MergeUBAllocations()(mod)


if __name__ == "__main__":
    tilelang.testing.main()

"""Tests for tirx.tvm_access_ptr handling in AnnotateMultiBufferEligible."""

import tilelang.ascend.language as T
import tilelang.testing
from tilelang.ascend import transform
from tvm import tirx
from testing.ascend._ir import kernel, nodes, seq
from testing.ascend.auto_schedule._scheduled_ir import unit


def test_tvm_access_ptr_read_before_write_blocks_multi_buffering():
    gm = tirx.decl_buffer((16,), "float16", name="gm", scope="global")
    ub = tirx.decl_buffer((16,), "float16", name="ub", scope="shared.dyn")
    i = tirx.Var("i", "int32")
    read_prev = tirx.Evaluate(tirx.call_extern("int32", "consume_prev", ub.access_ptr("r")))
    write_next = tirx.Evaluate(T.copy(gm, ub))
    loop = tirx.For(i, 0, 4, tirx.ForKind.SERIAL, unit(seq(read_prev, write_next)))
    mod = kernel(unit(loop, core=None), buffers=[ub], params=[gm])

    after = transform.AnnotateMultiBufferEligible()(mod)
    (owner,) = nodes(after, tirx.For)
    assert ub.data not in owner.annotations.get("multi_buffer_eligible", [])


def test_dense_write_before_tvm_access_ptr_read_allows_multi_buffering():
    gm = tirx.decl_buffer((16,), "float16", name="gm", scope="global")
    ub = tirx.decl_buffer((16,), "float16", name="ub", scope="shared.dyn")
    i = tirx.Var("i", "int32")
    write_cur = tirx.Evaluate(T.copy(gm, ub))
    read_cur = tirx.Evaluate(tirx.call_extern("int32", "consume_cur", ub.access_ptr("r")))
    loop = tirx.For(i, 0, 4, tirx.ForKind.SERIAL, unit(seq(write_cur, read_cur)))
    mod = kernel(unit(loop, core=None), buffers=[ub], params=[gm])

    after = transform.AnnotateMultiBufferEligible()(mod)
    (owner,) = nodes(after, tirx.For)
    assert ub.data in owner.annotations.get("multi_buffer_eligible", [])


if __name__ == "__main__":
    tilelang.testing.main()

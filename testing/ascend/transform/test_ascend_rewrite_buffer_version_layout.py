"""Tests for RewriteAscendBufferVersionLayout on strided versioned UB buffers."""

import tilelang.testing
from tilelang import tvm
from tilelang.ascend import transform
from tvm import tirx


def test_rewrite_buffer_version_layout_respects_leading_stride():
    # Version stride is already 32-byte aligned (16 * fp16 = 32 bytes),
    # even though shape[1] * fp16 = 8 bytes < 32 bytes.
    ub = tirx.decl_buffer((2, 4), "float16", name="ub", strides=[16, 1], scope="shared.dyn")
    body = tirx.AttrStmt(
        {ub.data: 2},
        "tl.buffer_version",
        1,
        tirx.SeqStmt(
            [
                tirx.AllocBuffer(ub),
                tirx.BufferStore(ub, tirx.const(1.0, "float16"), [0, 3]),
                tirx.BufferStore(ub, tirx.const(2.0, "float16"), [1, 0]),
            ]
        ),
    )
    before = tvm.IRModule({"main": tirx.PrimFunc([], body)})
    after = transform.RewriteAscendBufferVersionLayout()(before)
    seq = after["main"].body.seq
    assert [int(x) for x in seq[0].buffer.shape] == [2, 4]
    assert [int(x) for x in seq[1].indices] == [0, 3]
    assert [int(x) for x in seq[2].indices] == [1, 0]


def test_rewrite_buffer_version_layout_pads_unaligned_strided_slot():
    # Version stride is 8 * fp16 = 16 bytes (< 32 bytes), padded to 16 fp16 (32 bytes).
    # Version 0 col 2 has compact offset 2*2 = 4 (< 8) -> physical index 4.
    # Version 1 col 0 has compact offset 8 -> physical index 16 (within [32] allocation).
    ub = tirx.decl_buffer((2, 4), "float16", name="ub", strides=[8, 2], scope="shared.dyn")
    body = tirx.AttrStmt(
        {ub.data: 2},
        "tl.buffer_version",
        1,
        tirx.SeqStmt(
            [
                tirx.AllocBuffer(ub),
                tirx.BufferStore(ub, tirx.const(1.0, "float16"), [0, 2]),
                tirx.BufferStore(ub, tirx.const(2.0, "float16"), [1, 0]),
            ]
        ),
    )
    before = tvm.IRModule({"main": tirx.PrimFunc([], body)})
    after = transform.RewriteAscendBufferVersionLayout()(before)
    seq = after["main"].body.seq
    alloc_buf = seq[0].buffer
    assert [int(x) for x in alloc_buf.shape] == [32]
    assert int(seq[1].indices[0]) == 4
    assert int(seq[2].indices[0]) == 16


if __name__ == "__main__":
    tilelang.testing.main()

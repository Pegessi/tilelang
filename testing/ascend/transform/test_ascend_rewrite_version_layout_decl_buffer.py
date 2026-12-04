"""Tests for RewriteAscendBufferVersionLayout resolving version_carrier from DeclBuffer aliases."""

import pytest

from tilelang import tvm
from tilelang.ascend import transform
import tilelang.testing
from tvm import tirx


def test_rewrite_version_layout_pads_decl_buffer_ring_slots_to_32_bytes():
    raw = tirx.decl_buffer((20,), "float16", name="raw", scope="shared.dyn")
    ring = tirx.decl_buffer((2, 10), "float16", name="ring", data=raw.data, scope="shared.dyn")
    body = tirx.AttrStmt(
        {raw.data: 2},
        "tl.buffer_version",
        1,
        tirx.SeqStmt(
            [
                tirx.AllocBuffer(raw),
                tirx.DeclBuffer(ring),
                tirx.BufferStore(ring, tirx.const(1.0, "float16"), [1, 0]),
            ]
        ),
    )
    mod = tvm.IRModule({"main": tirx.PrimFunc([], body)})
    after = transform.RewriteAscendBufferVersionLayout()(mod)["main"]
    script = str(after)
    assert "(32,)" in script
    assert "ring[16]" in script


def test_rewrite_version_layout_decl_buffer_validates_cross_slot_pointer_span():
    raw = tirx.decl_buffer((20,), "float16", name="raw", scope="shared.dyn")
    ring = tirx.decl_buffer((2, 10), "float16", name="ring", data=raw.data, scope="shared.dyn")
    overwide_ptr = raw.access_ptr("r", offset=0, extent=16)
    body = tirx.AttrStmt(
        {raw.data: 2},
        "tl.buffer_version",
        1,
        tirx.SeqStmt(
            [
                tirx.AllocBuffer(raw),
                tirx.DeclBuffer(ring),
                tirx.Evaluate(overwide_ptr),
            ]
        ),
    )
    mod = tvm.IRModule({"main": tirx.PrimFunc([], body)})
    with pytest.raises(tvm.error.InternalError, match="crosses a 32-byte-aligned version slot"):
        transform.RewriteAscendBufferVersionLayout()(mod)


if __name__ == "__main__":
    tilelang.testing.main()

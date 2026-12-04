"""Tests for InferBufferAliases classifying bare UB accesses inside VECTOR blocks as PIPE_S."""

from testing.ascend._ir import nodes
from tilelang import tvm
from tilelang.ascend import transform
import tilelang.testing
from tvm import tirx


def _call(name, *args):
    return tirx.Evaluate(tirx.Call("void", tvm.ir.Op.get("tl." + name), list(args)))


def _may_alias_after_scalar_read_in_vector_block(release_pipe: str) -> bool:
    gm = tirx.decl_buffer((64,), "float32", name="gm")
    a = tirx.decl_buffer((64,), "float32", name="a", scope="shared.dyn")
    b = tirx.decl_buffer((64,), "float32", name="b", scope="shared.dyn")
    tmp = tirx.decl_buffer((1,), "float32", name="tmp", scope="local.var")

    body = tirx.SeqStmt(
        [
            _call("ascend_copy_gm_to_ubuf", a.access_ptr("w"), gm.access_ptr("r"), 0, 1, 256, 0, 0, 0, 0, 0, 0),
            _call("ascend_set_flag", "MTE2_S", 0),
            _call("ascend_wait_flag", "MTE2_S", 0),
            tirx.BufferStore(tmp, tirx.BufferLoad(a, [0]), [0]),
            _call("ascend_set_flag", release_pipe, 0),
            _call("ascend_wait_flag", release_pipe, 0),
            _call("ascend_copy_gm_to_ubuf", b.access_ptr("w"), gm.access_ptr("r"), 0, 1, 256, 0, 0, 0, 0, 0, 0),
        ]
    )
    mod = tvm.IRModule(
        {
            "main": tirx.PrimFunc(
                [gm.data],
                tirx.SeqStmt(
                    [
                        tirx.AllocBuffer(a),
                        tirx.AllocBuffer(b),
                        tirx.AllocBuffer(tmp),
                        tirx.SBlock([], [], [], "VECTOR", body),
                    ]
                ),
            )
        }
    )
    after = transform.InferBufferAliases()(mod)
    (contract,) = [node.node for node in nodes(after, tirx.AttrStmt) if node.attr_key == "tl.buffer_alias_map"]
    return b.data in contract[a.data]


def test_vector_block_bare_scalar_ub_read_requires_s_mte2_not_v_mte2():
    assert _may_alias_after_scalar_read_in_vector_block("S_MTE2") is True
    assert _may_alias_after_scalar_read_in_vector_block("V_MTE2") is False


if __name__ == "__main__":
    tilelang.testing.main()

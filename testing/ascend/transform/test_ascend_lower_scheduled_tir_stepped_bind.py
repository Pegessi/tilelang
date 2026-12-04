"""Regression tests for scalar Bind clamping in stepped pipelined loops in LowerScheduledTIR."""

import pytest

from tilelang import tvm
from tilelang.ascend import transform
from tvm import tirx as t


def _make_unit(body, stage=0, task=True):
    if task:
        body = t.AttrStmt({"core_mask": t.IntImm("int64", 5)}, "tl.ascend_task", 1, body)
    return t.AttrStmt({"stage": t.IntImm("int32", stage)}, "tl.schedule_unit", 1, body)


@pytest.mark.parametrize(
    "loop_min,extent,step",
    [
        (0, 5, 2),
        (3, 7, 3),
        (0, 6, 2),
        (0, 5, 1),
    ],
)
def test_stepped_pipeline_scalar_bind_preserves_all_in_bounds_iterations(loop_min, extent, step):
    i32 = lambda v: t.IntImm("int32", v)
    i = t.Var("i", "int32")
    x = t.Var("x", "int32")
    y = t.Var("y", "int32")
    a = t.decl_buffer((32,), "int32", name="A")
    b = t.decl_buffer((32,), "int32", name="B")

    loop = t.For(
        i,
        i32(loop_min),
        i32(extent),
        t.ForKind.SERIAL,
        t.SeqStmt(
            [
                _make_unit(t.Bind(x, i), stage=0),
                _make_unit(t.BufferStore(a, x, [i]), stage=0),
                _make_unit(t.Bind(y, i), stage=1),
                _make_unit(t.BufferStore(b, y, [i]), stage=1),
            ]
        ),
        step=i32(step),
    )
    root = t.SBlock([], [], [], "tilelang_root", _make_unit(loop, stage=0, task=False))
    func = t.PrimFunc([a.data, b.data], t.SBlockRealize([], True, root), buffer_map={a.data: a, b.data: b}).with_attr(
        {"global_symbol": "main", "target": tvm.target.Target("ascend")}
    )

    out = transform.LowerScheduledTIR()(tvm.IRModule({"main": func}))

    binds = []
    loops = []

    def _collect(node):
        if isinstance(node, t.Bind):
            binds.append(node)
        elif isinstance(node, t.For):
            loops.append(node)

    t.stmt_functor.post_order_visit(out["main"].body, _collect)
    assert len(loops) == 1
    assert len(binds) == 2

    out_var = loops[0].loop_var
    analyzer = tvm.arith.Analyzer()
    valid_iters = list(range(loop_min, loop_min + extent, step))

    for val in valid_iters:
        stage0_val = int(analyzer.simplify(t.stmt_functor.substitute(binds[0].value, {out_var: i32(val)})))
        assert stage0_val == val
        stage1_val = int(analyzer.simplify(t.stmt_functor.substitute(binds[1].value, {out_var: i32(val + step)})))
        assert stage1_val == val

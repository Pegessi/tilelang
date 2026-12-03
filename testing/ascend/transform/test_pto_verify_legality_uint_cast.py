"""Tests for VerifyPTOCodegenLegality handling wrapping signed-to-unsigned integer casts."""

from tilelang import tvm
from tilelang.ascend import transform
import tilelang.testing
from tvm import tirx


def test_verify_pto_codegen_legality_allows_wrapping_uint_cast():
    k = tirx.Var("k", "int32")
    u = tirx.Var("u", "uint32")
    n = tirx.Var("n", "int8")
    body = tirx.For(
        k,
        tirx.IntImm("int32", -1),
        tirx.IntImm("int32", 300),
        tirx.ForKind.SERIAL,
        tirx.SeqStmt(
            [
                tirx.Bind(u, tirx.Cast("uint32", k)),
                tirx.Bind(n, tirx.Cast("int8", k)),
                tirx.Evaluate(u),
                tirx.Evaluate(n),
            ]
        ),
    )
    mod = tvm.IRModule.from_expr(tirx.PrimFunc([], body))
    out_mod = transform.VerifyPTOCodegenLegality()(mod)
    assert "uint32" in str(out_mod)


if __name__ == "__main__":
    tilelang.testing.main()

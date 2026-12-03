"""Tests for integer and bool SIMT vector Broadcast codegen on the PTO backend."""

import pytest

import tilelang
import tilelang.ascend.language as T
from tilelang import tvm
from tilelang.ascend.target import normalize_pto_target


def _compile_ptodsl_if_available(ptodsl_source: str, tmp_path) -> None:
    pytest.importorskip("ptodsl")
    from tilelang.contrib.pto_toolchain import compile_ptodsl_to_pto, parse_pto_kernel_names

    names = parse_pto_kernel_names(ptodsl_source)
    assert names
    src_file = tmp_path / "kernel_ptodsl.py"
    pto_file = tmp_path / "kernel.pto"
    compile_ptodsl_to_pto(ptodsl_source, names, src_file, pto_file)
    assert pto_file.read_text(encoding="utf-8").strip()


@pytest.mark.parametrize(
    ("dtype", "expected_pto_type"),
    [
        ("int8", "pto.si8"),
        ("uint8", "pto.ui8"),
        ("int32", "pto.si32"),
        ("uint32", "pto.ui32"),
    ],
)
def test_pto_simt_integer_broadcast_codegen(dtype, expected_pto_type, tmp_path):
    @T.prim_func
    def main(A: T.Tensor((4,), dtype), C: T.Tensor((4,), dtype)):
        with T.Kernel(1), T.SimtVF(threads=1):
            local = T.alloc_local((4,), dtype)
            local[T.Ramp(0, 1, 4)] = A[T.Ramp(0, 1, 4)]
            C[T.Ramp(0, 1, 4)] = T.Broadcast(local[0], 4) + T.Broadcast(T.cast(3, dtype), 4)

    target = normalize_pto_target("pto")
    with target:
        source = tilelang.lower(main, target=target).kernel_source

    assert f"pto.Vec({expected_pto_type}, 4, init=" in source
    _compile_ptodsl_if_available(source, tmp_path)


def test_pto_direct_codegen_bool_and_wide_int_broadcast():
    tirx = tvm.tirx
    build_pto = tvm.ffi.get_global_func("target.build.tilelang_pto_without_compile")
    target = normalize_pto_target("pto")
    for elem_dtype, lanes, expected in [
        ("bool", 4, "pto.Vec(pto.i1, 4, init=1)"),
        ("int16", 4, "pto.Vec(pto.si16, 4, init=5)"),
        ("uint64", 2, "pto.Vec(pto.ui64, 2, init=5)"),
    ]:
        val = tirx.const(1 if elem_dtype == "bool" else 5, elem_dtype)
        bcast = tirx.Broadcast(val, lanes)
        sblock = tirx.SBlock([], [], [], "SIMT_VF", tirx.Evaluate(bcast))
        func = tirx.PrimFunc([], sblock).with_attr("global_symbol", "bcast_kernel").with_attr("tirx.is_global_func", True)
        source = build_pto(tvm.IRModule({"bcast_kernel": func}), target).inspect_source()
        assert expected in source


if __name__ == "__main__":
    tilelang.testing.main()

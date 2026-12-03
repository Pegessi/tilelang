"""Tests for persistent SIMT local buffer accesses outside T.SimtVF on PTO."""

import pytest

import tilelang
import tilelang.ascend.language as T
from tilelang.ascend.target import normalize_pto_target


def _compile_ptodsl_if_available(ptodsl_source: str, tmp_path) -> str:
    pytest.importorskip("ptodsl")
    from tilelang.contrib.pto_toolchain import compile_ptodsl_to_pto, parse_pto_kernel_names

    names = parse_pto_kernel_names(ptodsl_source)
    assert names
    src_file = tmp_path / "kernel_ptodsl.py"
    pto_file = tmp_path / "kernel.pto"
    compile_ptodsl_to_pto(ptodsl_source, names, src_file, pto_file)
    mlir = pto_file.read_text(encoding="utf-8")
    assert mlir.strip()
    return mlir


@pytest.mark.parametrize("dtype", ["float32", "int32"])
def test_pto_persistent_simt_local_buffer_outside_simtvf(dtype, tmp_path):
    @T.prim_func
    def main(Out: T.Tensor((16,), dtype)):
        with T.Kernel(1):
            ub = T.alloc_shared((16,), dtype)
            acc = T.alloc_local((1,), dtype)
            acc[0] = T.cast(0, dtype)
            with T.SimtVF(threads=1):
                acc[0] = acc[0] + T.cast(2, dtype)
            ub[0] = acc[0]
            T.copy(ub, Out)

    target = normalize_pto_target("pto")
    with target:
        source = tilelang.lower(main, target=target).kernel_source

    assert "acc = pto.alloc_buffer(" in source
    assert "acc[0]" not in source
    _compile_ptodsl_if_available(source, tmp_path)


if __name__ == "__main__":
    tilelang.testing.main()

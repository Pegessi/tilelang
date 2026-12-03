"""Tests for per-lane Philox RNG evaluation on vectorized BroadcastNode in PTO."""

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


@pytest.mark.parametrize("dist,method", [("uniform", ".rand_uniform("), ("normal", ".rand_normal(")])
def test_pto_composite_vectorized_rng_float_evaluates_per_lane(dist, method, tmp_path):
    @T.prim_func
    def main(X: T.Tensor((256,), "float32"), Out: T.Tensor((256,), "float32")):
        with T.Kernel(1):
            x_ub = T.alloc_shared((256,), "float32")
            out_ub = T.alloc_shared((256,), "float32")
            T.copy(X, x_ub)
            with T.SimtVF(threads=128):
                T.rng_init(42, 0, T.get_thread_binding(0))
                for i in T.Parallel(256):
                    out_ub[i] = x_ub[i] + T.rng_rand_float(dist=dist)
            T.copy(out_ub, Out)

    target = normalize_pto_target("pto")
    with target:
        source = tilelang.lower(main, target=target).kernel_source

    assert "init=_tl_rng_result_" not in source
    assert source.count(method) == 2
    assert "tl.vector_from_list(pto.f32," in source
    _compile_ptodsl_if_available(source, tmp_path)


def test_pto_composite_vectorized_rng_rand_evaluates_per_lane(tmp_path):
    @T.prim_func
    def main(X: T.Tensor((256,), "float32"), Out: T.Tensor((256,), "float32")):
        with T.Kernel(1):
            x_ub = T.alloc_shared((256,), "float32")
            out_ub = T.alloc_shared((256,), "float32")
            T.copy(X, x_ub)
            with T.SimtVF(threads=128):
                T.rng_init(42, 0, T.get_thread_binding(0))
                for i in T.Parallel(256):
                    out_ub[i] = x_ub[i] + T.cast(T.rng_rand(), "float32")
            T.copy(out_ub, Out)

    target = normalize_pto_target("pto")
    with target:
        source = tilelang.lower(main, target=target).kernel_source

    assert "init=_tl_rng_result_" not in source
    assert source.count(".rand(") == 2
    assert "tl.vector_from_list(pto.f32," in source
    _compile_ptodsl_if_available(source, tmp_path)


if __name__ == "__main__":
    tilelang.testing.main()

"""Tests for rejecting unsupported transpose=True on 8-bit SF_K GM->L1 copies."""

import pytest

import tilelang
import tilelang.ascend.language as T
from tilelang.ascend.target import normalize_pto_target
import tilelang.testing


def _make_transposed_uint8_sf_kernel():
    @T.prim_func
    def transposed_uint8_sf_gm_to_l1(
        X: T.Tensor((16, 128), "float8_e4m3fn"),
        W: T.Tensor((16, 128), "float8_e4m3fn"),
        SX: T.Tensor((4, 16), "uint8"),
        SW: T.Tensor((4, 16), "uint8"),
        O: T.Tensor((16, 16), "float32"),
    ):
        with T.Kernel(1):
            x1 = T.alloc_l1((16, 128), "float8_e4m3fn")
            w1 = T.alloc_l1((16, 128), "float8_e4m3fn")
            sx1 = T.alloc_l1((16, 4), "uint8")
            sw1 = T.alloc_l1((16, 4), "uint8")
            x0 = T.alloc_l0a((16, 128), "float8_e4m3fn")
            w0 = T.alloc_l0b((16, 128), "float8_e4m3fn")
            sx0 = T.alloc_l0a_sf(x0, sf_dtype="uint8")
            sw0 = T.alloc_l0b_sf(w0, sf_dtype="uint8")
            acc = T.alloc_l0c((16, 16), "float32")
            T.copy(X, x1)
            T.copy(W, w1)
            T.copy(SX, sx1, transpose=True)
            T.copy(SW, sw1, transpose=True)
            T.copy(x1, x0)
            T.copy(w1, w0)
            T.copy(sx1, sx0)
            T.copy(sw1, sw0)
            T.gemm_blockscaled(x0, w0, acc, sx0, sw0, transpose_B=True, clear_accum=True)
            T.copy(acc, O)

    return transposed_uint8_sf_gm_to_l1


def test_gm_to_l1_uint8_sf_transpose_rejected_with_value_error():
    kernel = _make_transposed_uint8_sf_kernel()
    with tilelang.tvm.target.Target("ascend"), pytest.raises(ValueError, match="8-bit SF_K buffer"):
        tilelang.lower(kernel, target="ascend")

    pytest.importorskip("ptodsl")
    pto_target = normalize_pto_target("pto")
    with pto_target, pytest.raises(ValueError, match="8-bit SF_K buffer"):
        tilelang.lower(kernel, target=pto_target)


if __name__ == "__main__":
    tilelang.testing.main()

"""Tests for AscendThreadSync rejecting non-block-uniform divergent SimtVF barriers."""

import pytest

import tilelang
import tilelang.ascend.language as T
import tilelang.testing
from tvm.error import InternalError


def test_ascend_thread_sync_rejects_warp_uniform_divergent_simtvf_barrier():
    @T.prim_func
    def divergent_warp_sync(A: T.Tensor((128,), "float32"), Out: T.Tensor((128,), "float32")):
        with T.Kernel(1):
            ub = T.alloc_shared((128,), "float32")
            with T.SimtVF(threads=128):
                for tx in T.Parallel(128):
                    if tx // 32 == 0:
                        ub[tx] = A[tx]
                        Out[tx] = ub[(tx + 16) % 32]

    with (
        tilelang.tvm.target.Target("ascend"),
        pytest.raises(InternalError, match="SimtVF syncthreads requires all threads in the block to participate"),
    ):
        tilelang.lower(divergent_warp_sync, target="ascend")


def test_ascend_thread_sync_allows_block_uniform_simtvf_barrier():
    @T.prim_func
    def uniform_sync(A: T.Tensor((128,), "float32"), Out: T.Tensor((128,), "float32"), flag: T.int32):
        with T.Kernel(1):
            ub = T.alloc_shared((128,), "float32")
            with T.SimtVF(threads=128):
                for tx in T.Parallel(128):
                    if flag > 0:
                        ub[tx] = A[tx]
                        Out[tx] = ub[(tx + 16) % 128]

    with tilelang.tvm.target.Target("ascend"):
        artifact = tilelang.lower(uniform_sync, target="ascend")
    assert "asc_syncthreads();" in artifact.kernel_source


if __name__ == "__main__":
    tilelang.testing.main()

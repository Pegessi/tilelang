"""Tests for AutoSchedule Z3SchedulePythonLoop deducting live-through outer on-chip buffers."""

import tilelang
import tilelang.ascend.language as T
import tilelang.testing


def test_autoschedule_deducts_live_through_ub_from_pipelined_loop_capacity():
    @T.prim_func
    def live_through_ub_kernel(
        P_in: T.Tensor((40960,), "float32"),
        P_out: T.Tensor((40960,), "float32"),
        A: T.Tensor((4, 16384), "float32"),
        B: T.Tensor((4, 16384), "float32"),
    ):
        with T.Kernel(1):
            # 160 KiB persistent UB live across the pipelined loop
            persistent_ub = T.alloc_shared((40960,), "float32")
            # 64 KiB streamed UB inside the pipelined loop:
            #   single-buffered: 229,376 bytes (224 KiB <= 248 KiB)
            #   double-buffered: 294,912 bytes (288 KiB > 248 KiB)
            tile_ub = T.alloc_shared((16384,), "float32")
            T.copy(P_in, persistent_ub)
            for i in T.Pipelined(4, num_stages=2):
                T.copy(A[i, :], tile_ub)
                T.copy(tile_ub, B[i, :])
            T.copy(persistent_ub, P_out)

    with tilelang.tvm.target.Target("ascend"):
        artifact = tilelang.lower(live_through_ub_kernel, target="ascend")

    host_ir = str(artifact.host_mod)
    assert "T.int64(229376)" in host_ir
    assert "294912" not in host_ir


if __name__ == "__main__":
    tilelang.testing.main()

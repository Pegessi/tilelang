"""Tests for InsertNd2Nz synchronizing synthesized nz_scratch when auto-schedule is disabled."""

import tilelang
import tilelang.ascend.language as T
import tilelang.testing


def test_insert_nd2nz_manual_schedule_fences_synthesized_nz_scratch():
    @T.prim_func
    def nd2nz_manual(
        X_gm: T.Tensor((64, 64), "float32"),
        I_gm: T.Tensor((64, 64), "float32"),
        Out_gm: T.Tensor((64, 64), "float32"),
    ):
        with T.Kernel(1):
            x_l1 = T.alloc_l1((64, 64), "float32")
            i_l1 = T.alloc_l1((64, 64), "float32")
            c_l0c = T.alloc_l0c((64, 64), "float32")
            with T.Vector():
                x_ub = T.alloc_shared((32, 64), "float32")
                T.dual_copy(X_gm, x_ub)
                T.ascend_set_flag("MTE2_MTE3", 0)
                T.ascend_wait_flag("MTE2_MTE3", 0)
                T.dual_copy(x_ub, x_l1)
                T.ascend_sync_inter_arrive("PIPE_MTE3", 0)
            with T.Cube():
                T.copy(I_gm, i_l1)
                T.ascend_sync_inter_wait("PIPE_MTE1", 0)
                T.gemm(x_l1, i_l1, c_l0c, transpose_B=True, clear_accum=True)
                T.copy(c_l0c, Out_gm)

    with (
        tilelang.tvm.target.Target("ascend"),
        tilelang.tvm.transform.PassContext(config={tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False}),
    ):
        artifact = tilelang.lower(nd2nz_manual, target="ascend")

    lines = [line.strip() for line in artifact.kernel_source.splitlines()]
    scatter_idx = next(i for i, line in enumerate(lines) if "ascend_nd2nz_scatter" in line)
    ub2l1_idx = next(i for i, line in enumerate(lines) if "asc_copy_ub2l1" in line)
    between = "\n".join(lines[scatter_idx + 1 : ub2l1_idx])
    assert "asc_sync();" in between, f"Missing V->MTE3 barrier between scatter and ub2l1:\n{artifact.kernel_source}"


if __name__ == "__main__":
    tilelang.testing.main()

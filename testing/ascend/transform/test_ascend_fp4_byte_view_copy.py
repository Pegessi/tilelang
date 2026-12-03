"""Tests for FP4 byte-view pointer normalization across GM<->UB and UB->L1 DMA copies."""

import tilelang
import tilelang.ascend.language as T
import tilelang.testing


def test_fp4_byte_view_gm_to_ub_and_ub_to_gm_slice_byte_offsets():
    @T.prim_func
    def fp4_byte_view_roundtrip(
        raw_in: T.Tensor((2, 32), "uint8"),
        raw_out: T.Tensor((2, 32), "uint8"),
    ):
        with T.Kernel(1):
            ub = T.alloc_shared((64,), "float4_e2m1fn")
            fp4_in = T.view(raw_in, shape=(2, 64), dtype="float4_e2m1fn")
            fp4_out = T.view(raw_out, shape=(2, 64), dtype="float4_e2m1fn")
            T.copy(fp4_in[1, :], ub)
            T.copy(ub, fp4_out[1, :])

    with tilelang.tvm.target.Target("ascend"):
        src = tilelang.lower(fp4_byte_view_roundtrip, target="ascend").kernel_source

    in_lines = [line for line in src.splitlines() if "asc_copy_gm2ub_align" in line]
    out_lines = [line for line in src.splitlines() if "asc_copy_ub2gm_align" in line]
    assert len(in_lines) == 1 and "fp4_in)[32]" in in_lines[0] and "[64]" not in in_lines[0]
    assert len(out_lines) == 1 and "fp4_out)[32]" in out_lines[0] and "[64]" not in out_lines[0]


def test_fp4_byte_view_ub_to_l1_slice_byte_offset():
    @T.prim_func
    def fp4_ub_byte_view_to_l1(raw_in: T.Tensor((2, 64), "uint8")):
        with T.Kernel(1):
            raw_ub = T.alloc_shared((2, 64), "uint8")
            fp4_ub = T.view(raw_ub, shape=(2, 128), dtype="float4_e2m1fn")
            x1 = T.alloc_l1((128,), "float4_e2m1fn")
            T.copy(raw_in, raw_ub)
            # 128 logical FP4 elements = 64 bytes -> row 1 starts at byte 64, not 128
            T.copy(fp4_ub[1, :], x1)

    with tilelang.tvm.target.Target("ascend"):
        src = tilelang.lower(fp4_ub_byte_view_to_l1, target="ascend").kernel_source

    ub2l1_lines = [line for line in src.splitlines() if "asc_copy_ub2l1" in line]
    assert len(ub2l1_lines) == 1 and "fp4_ub)[64]" in ub2l1_lines[0] and "[128]" not in ub2l1_lines[0]


if __name__ == "__main__":
    tilelang.testing.main()

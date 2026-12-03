"""Tests that DeepGEMM heuristic epilogue staging stays within the 248 KB Ascend UB budget."""

import re

import tilelang
import tilelang.testing
from examples.ascend.deepgemm.config import (
    GemmDesc,
    GemmType,
    Major,
    execution_config,
    select_gemm_config,
)
from examples.ascend.deepgemm.kernels.bf16_gemm import _build_kernel

UB_LIMIT_BYTES = 248 * 1024


def test_deepgemm_heuristic_respects_248kb_ub_budget():
    desc = GemmDesc(
        m=4096,
        n=4096,
        k=512,
        a_dtype="bfloat16",
        b_dtype="bfloat16",
        cd_dtype="float32",
        major_a=Major.K,
        major_b=Major.K,
        acc=False,
        gemm_type=GemmType.Normal,
        epilogue_kind="alpha",
    )
    cfg = execution_config(desc, select_gemm_config(desc))
    epilogue_bytes = cfg.mad_m * cfg.mad_n * 4 * cfg.num_epilogue_stages
    assert epilogue_bytes <= UB_LIMIT_BYTES

    func = _build_kernel(
        4096,
        4096,
        512,
        Major.K,
        Major.K,
        "float32",
        False,
        cfg,
        GemmType.Normal,
        epilogue_kind="alpha",
    )
    with tilelang.tvm.target.Target("ascend"):
        artifact = tilelang.lower(func, target="ascend")

    matches = re.findall(r"__ubuf__\s+uint8_t\s+buf_dyn_shmem\[(\d+)\]", artifact.kernel_source)
    if matches:
        assert max(int(sz) for sz in matches) <= UB_LIMIT_BYTES


if __name__ == "__main__":
    tilelang.testing.main()

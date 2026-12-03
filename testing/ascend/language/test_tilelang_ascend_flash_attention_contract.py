"""Tests for FwdTiling.block_q validation in Ascend FlashAttention forward builder."""

import pytest

import tilelang
import tilelang.testing
from examples.ascend.flash_attention.core import FwdTiling, flash_attention_fwd


@pytest.mark.parametrize("bad_block_q", [64, 256])
def test_flash_attention_fwd_rejects_unsupported_block_q(bad_block_q):
    with pytest.raises(AssertionError, match="block_q == 128"):
        flash_attention_fwd(q_len=256, kv_len=256, head_dim=128, tiling=FwdTiling(block_q=bad_block_q))


def test_flash_attention_fwd_default_tiling_lowers():
    fn = flash_attention_fwd(q_len=128, kv_len=128, head_dim=128, tiling=FwdTiling(block_q=128))
    with tilelang.tvm.target.Target("ascend"):
        artifact = tilelang.lower(fn, target="ascend")
    assert "simd_inst::" in artifact.kernel_source


if __name__ == "__main__":
    tilelang.testing.main()

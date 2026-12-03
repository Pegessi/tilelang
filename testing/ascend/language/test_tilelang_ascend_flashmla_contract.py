"""Tests for FlashMLA zero-stride broadcast index views and decode KV storage defaults."""

import pytest

import tilelang
import tilelang.testing
from examples.ascend.flashmla.kernel import sparse_attention


def test_flashmla_preserves_zero_index_strides():
    fn = sparse_attention(
        nq=4,
        nk=256,
        topk=128,
        kv_format="fp8",
        index_stride=0,
        extra_topk=64,
        extra_format="fp4",
        extra_index_stride=0,
    )
    bufs = {b.name: b for b in fn.buffer_map.values()}
    assert [int(x) for x in bufs["Indices"].strides] == [0, 1]
    assert [int(x) for x in bufs["ExtraIndices"].strides] == [0, 1]
    assert [int(x) for x in bufs["KV"].shape] == [256 * 528]
    assert [int(x) for x in bufs["ExtraKV"].shape] == [256 * 288]

    with pytest.raises(ValueError, match="positive"):
        sparse_attention(nq=4, nk=256, topk=128, kv_format="fp8", kv_storage_bytes=0)


if __name__ == "__main__":
    tilelang.testing.main()

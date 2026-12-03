"""Tests for msprof._parse_ffts_profile mixed AIC+AIV and multi-subcore FFTS duration spans."""

import struct

from tilelang.profiler.msprof import _parse_ffts_profile
import tilelang.testing


def _pack_task_track(seq: int, name_hash: int) -> bytes:
    vals = [0] * 8
    vals[3] = (seq & 0xFFFF) << 32
    vals[5] = name_hash
    return struct.pack("<8q", *vals)


def _pack_ffts(seq: int, *, is_aiv: bool, total_cycles: int, start_ns: int, end_ns: int) -> bytes:
    vals = [0] * 16
    vals[0] = (seq & 0xFFFF) << 32
    vals[1] = total_cycles
    vals[2] = (1 << 31) if is_aiv else 0
    vals[4 if is_aiv else 5] = total_cycles // 2
    vals[14] = start_ns
    vals[15] = end_ns
    return struct.pack("<16q", *vals)


def test_parse_ffts_profile_mixed_aic_aiv_span(tmp_path):
    name_hash = 123456
    (tmp_path / "hash_dic.slice_0").write_text(f"{name_hash}:mixed_gemm_epilogue\n")
    (tmp_path / "task_track.slice_0").write_bytes(_pack_task_track(1, name_hash) + _pack_task_track(2, name_hash))
    # Launch 1: AIC [0, 10_000], AIV [5_000, 50_000] -> span 50_000 ns
    # Launch 2: AIV prologue [100_000, 115_000], AIC [110_000, 140_000] -> span 40_000 ns
    # Average over n_repeat=2 -> 45_000 ns
    (tmp_path / "ffts_profile.data.0.slice_0").write_bytes(
        _pack_ffts(1, is_aiv=False, total_cycles=1000, start_ns=0, end_ns=10_000)
        + _pack_ffts(1, is_aiv=True, total_cycles=4500, start_ns=5_000, end_ns=50_000)
        + _pack_ffts(2, is_aiv=True, total_cycles=1500, start_ns=100_000, end_ns=115_000)
        + _pack_ffts(2, is_aiv=False, total_cycles=3000, start_ns=110_000, end_ns=140_000)
    )
    profiles = _parse_ffts_profile(tmp_path, n_repeat=2)
    assert profiles["mixed_gemm_epilogue"].dur_ns == 45_000.0


def test_parse_ffts_profile_parallel_aiv_subcores_do_not_double_count(tmp_path):
    name_hash = 654321
    (tmp_path / "hash_dic.slice_0").write_text(f"{name_hash}:dual_aiv_vector\n")
    (tmp_path / "task_track.slice_0").write_bytes(_pack_task_track(7, name_hash))
    # Two parallel AIV subcores in launch seq=7: [1_000, 21_000] and [2_000, 23_000] -> span 22_000 ns
    (tmp_path / "ffts_profile.data.0.slice_0").write_bytes(
        _pack_ffts(7, is_aiv=True, total_cycles=2000, start_ns=1_000, end_ns=21_000)
        + _pack_ffts(7, is_aiv=True, total_cycles=2100, start_ns=2_000, end_ns=23_000)
    )
    profiles = _parse_ffts_profile(tmp_path, n_repeat=1)
    assert profiles["dual_aiv_vector"].dur_ns == 22_000.0


if __name__ == "__main__":
    tilelang.testing.main()

"""Ascend msprof timing implementation."""

from __future__ import annotations

import os
import shutil
import signal
import struct
import tempfile
from collections import defaultdict
from collections.abc import Callable
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from dataclasses import dataclass
from pathlib import Path

import torch

from .torch_bench import _flush_cache


@dataclass
class KernelProfile:
    """Per-kernel profiling result with AIC and AIV pipe utilization.

    All pipe fields are ratios in [0, 1] relative to their own total_cycles.
    """

    dur_ns: float
    # AIC pipes
    aic_total_cycles: int = 0
    aic_mad: float = 0.0
    aic_scalar: float = 0.0
    aic_mte1: float = 0.0
    aic_mte2: float = 0.0
    aic_mte3: float = 0.0
    aic_fixpipe: float = 0.0
    # AIV pipes
    aiv_total_cycles: int = 0
    aiv_vec: float = 0.0
    aiv_scalar: float = 0.0
    aiv_mte2: float = 0.0
    aiv_mte3: float = 0.0

    def __add__(self, other: KernelProfile) -> KernelProfile:
        """Sum two profiles: dur_ns adds, pipe ratios are cycle-weighted averages."""
        aic_c = self.aic_total_cycles + other.aic_total_cycles
        aiv_c = self.aiv_total_cycles + other.aiv_total_cycles
        wa = self.aic_total_cycles / aic_c if aic_c else 0
        wb = other.aic_total_cycles / aic_c if aic_c else 0
        va = self.aiv_total_cycles / aiv_c if aiv_c else 0
        vb = other.aiv_total_cycles / aiv_c if aiv_c else 0
        return KernelProfile(
            dur_ns=self.dur_ns + other.dur_ns,
            aic_total_cycles=aic_c,
            aic_mad=self.aic_mad * wa + other.aic_mad * wb,
            aic_scalar=self.aic_scalar * wa + other.aic_scalar * wb,
            aic_mte1=self.aic_mte1 * wa + other.aic_mte1 * wb,
            aic_mte2=self.aic_mte2 * wa + other.aic_mte2 * wb,
            aic_mte3=self.aic_mte3 * wa + other.aic_mte3 * wb,
            aic_fixpipe=self.aic_fixpipe * wa + other.aic_fixpipe * wb,
            aiv_total_cycles=aiv_c,
            aiv_vec=self.aiv_vec * va + other.aiv_vec * vb,
            aiv_scalar=self.aiv_scalar * va + other.aiv_scalar * vb,
            aiv_mte2=self.aiv_mte2 * va + other.aiv_mte2 * vb,
            aiv_mte3=self.aiv_mte3 * va + other.aiv_mte3 * vb,
        )

    @property
    def dur_us(self) -> float:
        return self.dur_ns / 1000

    def tflops(self, flops: float) -> float:
        return flops / self.dur_ns / 1000

    def gbps(self, bytes: float) -> float:
        return bytes / self.dur_ns

    def __repr__(self):
        def _fmt(label, val):
            return f"{label}={val * 100:.1f}%" if val > 0.001 else None

        parts = [f"{self.dur_ns / 1000:.1f}us"]
        for s in [
            _fmt("mad", self.aic_mad),
            _fmt("aic_mte2", self.aic_mte2),
            _fmt("aic_mte1", self.aic_mte1),
            _fmt("aic_fix", self.aic_fixpipe),
            _fmt("aiv_vec", self.aiv_vec),
            _fmt("aiv_mte2", self.aiv_mte2),
            _fmt("aiv_mte3", self.aiv_mte3),
        ]:
            if s:
                parts.append(s)
        if self.aic_total_cycles:
            parts.append(f"aic_cycles={self.aic_total_cycles}")
        if self.aiv_total_cycles:
            parts.append(f"aiv_cycles={self.aiv_total_cycles}")
        return f"KernelProfile({', '.join(parts)})"


def _parse_ffts_profile(prof_path: Path, n_repeat: int) -> dict[str, KernelProfile]:
    hash_to_name: dict[int, str] = {}
    for f in sorted(prof_path.rglob("*hash_dic.slice_*")):
        if f.name.endswith(".done"):
            continue
        text = f.read_bytes().decode("utf-8", errors="replace")
        for line in text.strip().split("\n"):
            parts = line.split(":", 1)
            if len(parts) == 2:
                try:
                    h = int(parts[0])
                    if h >= 2**63:
                        h -= 2**64
                    hash_to_name[h] = parts[1]
                except ValueError:
                    pass

    seq_to_name: dict[int, str] = {}
    for f in sorted(prof_path.rglob("*task_track.slice_*")):
        if f.name.endswith(".done"):
            continue
        data = f.read_bytes()
        for i in range(len(data) // 64):
            vals = struct.unpack_from("<8q", data, i * 64)
            seq = (vals[3] >> 32) & 0xFFFF
            name_hash = vals[5]
            if name_hash != 0:
                seq_to_name[seq] = hash_to_name.get(name_hash, f"<unknown {name_hash}>")

    aic_records: dict[str, list[dict[str, float]]] = defaultdict(list)
    aiv_records: dict[str, list[dict[str, float]]] = defaultdict(list)
    # Track [min_start_ns, max_end_ns] per launch occurrence across AIC and AIV
    # subtask records sharing the same task sequence ID.
    launch_spans: dict[str, list[list[int]]] = defaultdict(list)
    active_seq_span: dict[tuple[str, int], list[int]] = {}
    last_seen_seq: dict[str, int] = {}

    for f in sorted(prof_path.rglob("ffts_profile*")):
        if f.name.endswith(".done") or f.stat().st_size == 0:
            continue
        data = f.read_bytes()
        for i in range(len(data) // 128):
            vals = struct.unpack_from("<16q", data, i * 128)
            total_cycles = vals[1]
            if total_cycles == 0:
                continue
            seq = (vals[0] >> 32) & 0xFFFF
            is_aiv = vals[2] >= (1 << 31)
            start_ns = int(vals[14])
            end_ns = int(vals[15])
            dur_ns = float(end_ns - start_ns)
            name = seq_to_name.get(seq, "<unknown>")
            metrics = {
                "dur_ns": dur_ns,
                "total_cycles": float(total_cycles),
                "vec": vals[4] / total_cycles,
                "mad": vals[5] / total_cycles,
                "scalar": vals[6] / total_cycles,
                "mte1": vals[7] / total_cycles,
                "mte2": vals[8] / total_cycles,
                "mte3": vals[9] / total_cycles,
                "fixpipe": vals[12] / total_cycles,
            }
            if is_aiv:
                aiv_records[name].append(metrics)
            else:
                aic_records[name].append(metrics)

            prev_seq = last_seen_seq.get(name)
            if prev_seq is not None and seq < prev_seq:
                # 16-bit sequence wraparound starts a new epoch of task IDs.
                for k in [k for k in active_seq_span if k[0] == name]:
                    active_seq_span.pop(k, None)
            last_seen_seq[name] = seq

            span_key = (name, seq)
            span = active_seq_span.get(span_key)
            if span is None:
                span = [start_ns, end_ns]
                active_seq_span[span_key] = span
                launch_spans[name].append(span)
            else:
                if start_ns < span[0]:
                    span[0] = start_ns
                if end_ns > span[1]:
                    span[1] = end_ns

    profiles: dict[str, KernelProfile] = {}
    for name in set(aic_records.keys()) | set(aiv_records.keys()):
        aic_list = aic_records.get(name, [])
        aiv_list = aiv_records.get(name, [])
        spans = launch_spans.get(name, [])
        n_aic = len(aic_list) or 1
        n_aiv = len(aiv_list) or 1
        total_span_ns = sum(float(end - start) for start, end in spans)
        profiles[name] = KernelProfile(
            dur_ns=total_span_ns / n_repeat,
            aic_total_cycles=int(sum(m["total_cycles"] for m in aic_list) / n_repeat),
            aic_mad=sum(m["mad"] for m in aic_list) / n_aic,
            aic_scalar=sum(m["scalar"] for m in aic_list) / n_aic,
            aic_mte1=sum(m["mte1"] for m in aic_list) / n_aic,
            aic_mte2=sum(m["mte2"] for m in aic_list) / n_aic,
            aic_mte3=sum(m["mte3"] for m in aic_list) / n_aic,
            aic_fixpipe=sum(m["fixpipe"] for m in aic_list) / n_aic,
            aiv_total_cycles=int(sum(m["total_cycles"] for m in aiv_list) / n_repeat),
            aiv_vec=sum(m["vec"] for m in aiv_list) / n_aiv,
            aiv_scalar=sum(m["scalar"] for m in aiv_list) / n_aiv,
            aiv_mte2=sum(m["mte2"] for m in aiv_list) / n_aiv,
            aiv_mte3=sum(m["mte3"] for m in aiv_list) / n_aiv,
        )
    return profiles


def bench_with_msprof(
    fn: Callable,
    cache: torch.Tensor,
    n_repeat: int,
    detailed: bool = False,
) -> float:
    """Benchmark using torch_npu msprof timing."""
    import torch_npu.profiler

    @contextmanager
    def _suppress_output(suppress: bool):
        if not suppress:
            yield
            return

        with open(os.devnull, "w") as devnull, redirect_stderr(devnull), redirect_stdout(devnull):
            yield

    @contextmanager
    def _defer_signals():
        pending_signal = None

        def _handler(signum, frame):
            nonlocal pending_signal
            pending_signal = signum

        old_sigint = signal.signal(signal.SIGINT, _handler)
        old_sigterm = signal.signal(signal.SIGTERM, _handler)
        try:
            yield
        finally:
            signal.signal(signal.SIGINT, old_sigint)
            signal.signal(signal.SIGTERM, old_sigterm)
            if pending_signal == signal.SIGINT:
                raise KeyboardInterrupt()
            if pending_signal == signal.SIGTERM:
                raise SystemExit(128 + signal.SIGTERM)

    @contextmanager
    def _prof_work_path():
        key = "ASCEND_WORK_PATH"
        old = os.environ.get(key)
        tmp_dir = tempfile.mkdtemp(prefix="tilelang_prof_")
        os.environ[key] = tmp_dir
        try:
            yield tmp_dir
        finally:
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def _nop_trace_ready(_prof):
        pass

    def _sum_profiles(profiles):
        total = profiles[0]
        for profile in profiles[1:]:
            total += profile
        return total

    experimental_config = torch_npu.profiler._ExperimentalConfig(
        export_type=[torch_npu.profiler.ExportType.Text],
        profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
        msprof_tx=False,
        aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
        l2_cache=False,
        op_attr=False,
        data_simplification=False,
        record_op_args=False,
        gc_detect_threshold=None,
    )

    with _prof_work_path() as prof_dir, _defer_signals(), _suppress_output(True):
        with torch_npu.profiler.profile(
            activities=[torch_npu.profiler.ProfilerActivity.NPU],
            record_shapes=False,
            profile_memory=False,
            with_stack=False,
            with_flops=False,
            with_modules=False,
            experimental_config=experimental_config,
            on_trace_ready=_nop_trace_ready,
        ):
            for _ in range(n_repeat):
                _flush_cache(cache)
                fn()
            torch.npu.synchronize()

        if detailed:
            profiles = _parse_ffts_profile(Path(prof_dir), n_repeat)
            # Exclude cache-flush kernels (e.g. Zero / Fill / InplaceZero)
            user_profiles = [
                prof for kname, prof in profiles.items() if not any(tag in kname for tag in ("Zero", "Fill", "ZerosLike", "Memset"))
            ]
            if user_profiles:
                return _sum_profiles(user_profiles)

        # Fallback / non-detailed: parse op_summary_*.csv or ffts_profile
        profiles = _parse_ffts_profile(Path(prof_dir), n_repeat)
        user_profiles = [
            prof for kname, prof in profiles.items() if not any(tag in kname for tag in ("Zero", "Fill", "ZerosLike", "Memset"))
        ]
        if user_profiles:
            return _sum_profiles(user_profiles).dur_ns / 1e6
        return 0.0

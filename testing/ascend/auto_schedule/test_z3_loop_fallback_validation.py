"""Tests for z3_schedule_loop_python validating SRAM capacity and data_deps in sequential fallback."""

import pytest

from tilelang.ascend.transform.z3_scheduler import z3_schedule_loop_python
import tilelang.testing


def test_z3_loop_fallback_rejects_single_version_memory_overflow():
    with pytest.raises(RuntimeError, match="exceeding hardware capacity"):
        z3_schedule_loop_python(
            num_stages=2,
            latencies=[10, 10],
            iis=[10, 10],
            resource_flags=[2, 4],
            data_deps=[(0, 1, 0, 10)],
            resource_deps=[],
            owner_exclusion_deps=[],
            pipe_order_deps=[],
            buffer_sizes=[512 * 1024],
            memory_groups=[[192 * 1024, 0]],
        )


def test_z3_loop_fallback_rejects_backward_intra_iteration_dependency():
    with pytest.raises(RuntimeError, match="cannot satisfy data dependency"):
        z3_schedule_loop_python(
            num_stages=2,
            latencies=[10, 10],
            iis=[10, 10],
            resource_flags=[2, 4],
            data_deps=[(0, 1, 0, 10), (1, 0, 0, 10)],
            resource_deps=[],
            owner_exclusion_deps=[],
            pipe_order_deps=[],
            buffer_sizes=[],
            memory_groups=[],
        )


if __name__ == "__main__":
    tilelang.testing.main()

"""Test T.print() on Ascend target."""

import tilelang
import tilelang.ascend.language as T
import tilelang.testing


def _source(program):
    with (
        tilelang.tvm.target.Target("ascend"),
        tilelang.transform.PassContext(config={tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False}),
    ):
        return tilelang.lower(program, target="ascend").kernel_source


def test_prim_expr_with_msg():
    """T.print(expr, msg=...) → debug_print_var via template."""

    @T.prim_func
    def program(Q: T.Tensor((16, 16), T.float32)):
        with T.Kernel(32) as bx:
            T.print(bx + 42, msg="block_val")

    source = _source(program)
    assert "debug_print_var" in source
    assert "block_val" in source


def test_shared_print():
    """T.print(shared buffer) → debug_print_buffer_value via template."""

    @T.prim_func
    def program(Q: T.Tensor((16, 16), T.float32)):
        with T.Kernel(64) as bx:
            shared_buf = T.alloc_shared([16, 16], T.float32)
            with T.SimtVF(threads=128):
                for i, j in T.Parallel(16, 16):
                    shared_buf[i, j] = bx
            T.print(shared_buf)

    source = _source(program)
    assert "debug_print_buffer_value" in source
    assert "AscendC::DumpTensor" not in source
    assert "AscendC::printf" not in source


def test_global_print():
    """T.print(global buffer) → debug_print_buffer_value via template."""

    @T.prim_func
    def program(Q: T.Tensor((16, 16), T.float32)):
        with T.Kernel(16) as bx:
            with T.SimtVF(threads=128):
                for i in T.Parallel(16):
                    Q[bx, i] = bx
            if bx == 0:
                T.print(Q)

    source = _source(program)
    assert "debug_print_buffer_value" in source
    assert "AscendC::DumpTensor" not in source
    assert "AscendC::printf" not in source


def test_simtvf_inside():
    """T.print() inside SimtVF → debug_print_var via template."""

    @T.prim_func
    def program(Q: T.Tensor((4,), T.float32)):
        with T.Kernel(1) as bx:
            shared_buf = T.alloc_shared([16, 16], T.float32)
            with T.SimtVF(threads=128):
                for i, j in T.Parallel(16, 16):
                    shared_buf[i, j] = bx
                tid = T.get_thread_binding()
                T.print(tid, msg="tid")

    source = _source(program)
    assert "debug_print_var" in source


def test_float_var():
    """T.print(float_expr) → debug_print_var via template."""

    @T.prim_func
    def program(Q: T.Tensor((16, 16), T.float32)):
        with T.Kernel(32) as bx:
            val = bx * 3.14
            T.print(val, msg="float_val")

    source = _source(program)
    assert "debug_print_var" in source


def test_fp8_print_traits_decode_all_byte_values_and_format_values(tmp_path):
    """Verify debug.h formats FP8 scalar and buffer values instead of dtype=unknown %p."""
    import math
    import shutil
    import subprocess
    from pathlib import Path
    import pytest
    import torch

    gxx = shutil.which("g++")
    if gxx is None:
        pytest.skip("g++ is required for host C++ verification of debug.h")

    for dtype in ("float8_e4m3fn", "float8_e5m2"):

        @T.prim_func
        def program(Q: T.Tensor((16,), dtype)):
            with T.Kernel(1):
                T.print(Q)
                with T.SimtVF(threads=32):
                    if T.get_thread_binding() == 0:
                        T.print(Q[0], msg="elem")

        src = _source(program)
        assert "debug_print_buffer_value" in src
        assert "debug_print_var" in src

    repo_root = Path(__file__).resolve().parents[3]
    stub_dir = tmp_path / "stubs"
    (stub_dir / "c_api").mkdir(parents=True)
    (stub_dir / "simt_api").mkdir(parents=True)

    (stub_dir / "c_api" / "asc_simd.h").write_text(
        """#pragma once
#include <cstdint>
#define __aicore__
#define __simt_callee__
#define __gm__
#define __SIMT_DEVICE_FUNCTIONS_DECL__
struct half { uint16_t x; operator float() const { return 0.0f; } };
struct bfloat16_t { uint16_t x; operator float() const { return 0.0f; } };
struct float8_e4m3_t { uint8_t x; };
struct float8_e5m2_t { uint8_t x; };
""",
        encoding="utf-8",
    )
    (stub_dir / "simt_api" / "asc_fp16.h").write_text(
        """#pragma once
#include <cstdint>
struct float2 { float x, y; };
struct half2 { uint32_t x; };
struct bfloat16x2_t { uint32_t x; };
inline float2 __half22float2(half2) { return {0.0f, 0.0f}; }
inline float2 __bfloat1622float2(bfloat16x2_t) { return {0.0f, 0.0f}; }
inline half2 __float22half2_rn(float2) { return {0}; }
inline bfloat16x2_t __float22bfloat162_rn(float2) { return {0}; }
""",
        encoding="utf-8",
    )
    (stub_dir / "simt_api" / "asc_fp8.h").write_text(
        """#pragma once
#include <cstdint>
#include "c_api/asc_simd.h"
#include "simt_api/asc_fp16.h"
using __asc_fp8x2_storage_t = uint16_t;
struct float8_e4m3x2_t { uint16_t x; };
struct float8_e5m2x2_t { uint16_t x; };
constexpr int __ASC_SATFINITE = 0;
constexpr int __ASC_E4M3 = 0;
constexpr int __ASC_E5M2 = 1;
inline __asc_fp8x2_storage_t __asc_cvt_float2_to_fp8x2(float2, int, int) { return 0; }
inline float2 __e4m3x22float2(float8_e4m3x2_t) { return {0.0f, 0.0f}; }
inline float2 __e5m2x22float2(float8_e5m2x2_t) { return {0.0f, 0.0f}; }
""",
        encoding="utf-8",
    )

    e4_ref = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float().tolist()
    e5_ref = torch.arange(256, dtype=torch.uint8).view(torch.float8_e5m2).float().tolist()

    harness = tmp_path / "test_debug_fp8.cc"
    harness.write_text(
        """#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
static int block_idx = 0;
static struct { int x = 0; } blockIdx;
#include "tl_templates/ascend/debug.h"

int main() {
  for (int b = 0; b < 256; ++b) {
    float v4 = __asc_aicore::fp8_e4m3fn_bits_to_float(static_cast<uint8_t>(b));
    float v5 = __asc_aicore::fp8_e5m2_bits_to_float(static_cast<uint8_t>(b));
    printf("BITS %d %.17g %.17g\\n", b, v4, v5);
  }
  tl::float_e4m3_t s_e4 = tl::float_e4m3_t::from_bits(0x3c); // 1.5
  float8_e4m3_t g_e4{0x3c};
  tl::float_e5m2_t s_e5 = tl::float_e5m2_t::from_bits(0x3e); // 1.5
  float8_e5m2_t g_e5{0x3e};
  __asc_simt_vf::debug_print_var("e4_var", s_e4);
  __asc_aicore::debug_print_buffer_value("buf_e4", "Q", 0, g_e4);
  __asc_simt_vf::debug_print_var("e5_var", s_e5);
  __asc_aicore::debug_print_buffer_value("buf_e5", "Q", 1, g_e5);
  return 0;
}
""",
        encoding="utf-8",
    )
    exe = tmp_path / "test_debug_fp8"
    subprocess.run(
        [gxx, "-std=c++17", "-O2", f"-I{stub_dir}", f"-I{repo_root / 'src'}", str(harness), "-o", str(exe)],
        check=True,
    )
    out = subprocess.check_output([str(exe)], text=True)
    assert "dtype=unknown" not in out
    assert "msg='e4_var' BlockIdx=0: dtype=float8_e4m3fn value=1.500000" in out
    assert "msg='buf_e4' BlockIdx=0: buffer=Q, index=0, dtype=float8_e4m3fn value=1.500000" in out
    assert "msg='e5_var' BlockIdx=0: dtype=float8_e5m2 value=1.500000" in out
    assert "msg='buf_e5' BlockIdx=0: buffer=Q, index=1, dtype=float8_e5m2 value=1.500000" in out

    lines = [ln for ln in out.splitlines() if ln.startswith("BITS ")]
    assert len(lines) == 256
    for ln in lines:
        _, b_s, v4_s, v5_s = ln.split()
        b = int(b_s)
        v4 = float(v4_s)
        v5 = float(v5_s)
        if math.isnan(e4_ref[b]):
            assert math.isnan(v4)
        else:
            assert v4 == e4_ref[b], f"e4m3fn mismatch at byte {b:#04x}: {v4} vs {e4_ref[b]}"
        if math.isnan(e5_ref[b]):
            assert math.isnan(v5)
        elif math.isinf(e5_ref[b]):
            assert math.isinf(v5) and ((v5 > 0) == (e5_ref[b] > 0))
        else:
            assert v5 == e5_ref[b], f"e5m2 mismatch at byte {b:#04x}: {v5} vs {e5_ref[b]}"


if __name__ == "__main__":
    tilelang.testing.main()

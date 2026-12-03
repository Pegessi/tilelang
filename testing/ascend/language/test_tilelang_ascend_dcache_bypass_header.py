"""Host C++20 compilation and execution tests for tl_templates/ascend/dcache_bypass.h."""

from pathlib import Path
import shutil
import subprocess

import pytest

import tilelang
import tilelang.ascend.language as T
import tilelang.testing


@pytest.mark.parametrize("dtype,ctype", [("int8", "int8_t"), ("uint8", "uint8_t"), ("int16", "int16_t"), ("uint16", "uint16_t")])
def test_dcache_bypass_narrow_integer_arithmetic_compiles_and_executes(dtype, ctype, tmp_path):
    cxx = shutil.which("g++") or shutil.which("clang++")
    if cxx is None:
        pytest.skip("C++20 host compiler required")

    @T.prim_func
    def scalar_inc(x: T.Tensor((16,), dtype)):
        with T.Kernel(1):
            x[0] = x[0] + T.cast(1, dtype)

    with tilelang.tvm.target.Target("ascend"):
        cce_source = tilelang.lower(scalar_inc, target="ascend").kernel_source

    bypass_lines = [line.strip() for line in cce_source.splitlines() if "write_gm_bypass_dcache" in line]
    assert bypass_lines, f"Expected write_gm_bypass_dcache in:\n{cce_source}"

    src_include = Path(tilelang.__file__).resolve().parents[1] / "src"
    cpp_file = tmp_path / "test_dcache_bypass.cpp"
    bin_file = tmp_path / "test_dcache_bypass"
    cpp_file.write_text(
        f"""
#define __aicore__
#define __gm__
#include <cassert>
#include <cstdint>
inline uint8_t asc_load_dev(uint8_t* p) {{ return *p; }}
inline uint16_t asc_load_dev(uint16_t* p) {{ return *p; }}
inline uint32_t asc_load_dev(uint32_t* p) {{ return *p; }}
inline uint64_t asc_load_dev(uint64_t* p) {{ return *p; }}
inline void asc_store_dev(uint8_t* p, uint8_t v) {{ *p = v; }}
inline void asc_store_dev(uint16_t* p, uint16_t v) {{ *p = v; }}
inline void asc_store_dev(uint32_t* p, uint32_t v) {{ *p = v; }}
inline void asc_store_dev(uint64_t* p, uint64_t v) {{ *p = v; }}
#include "tl_templates/ascend/dcache_bypass.h"

int main() {{
    {ctype} x[16] = {{41}};
    {bypass_lines[0]}
    assert(x[0] == 42);
    return 0;
}}
""",
        encoding="utf-8",
    )
    subprocess.run([cxx, "-std=c++20", "-O2", "-Werror", f"-I{src_include}", str(cpp_file), "-o", str(bin_file)], check=True)
    subprocess.run([str(bin_file)], check=True)


if __name__ == "__main__":
    tilelang.testing.main()

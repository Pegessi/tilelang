"""Tests for scalar FP8 global memory and vendor float8_e4m3_t bridging in AscendC T.SimtVF."""

import tilelang
import tilelang.ascend.language as T
import tilelang.testing


def test_ascend_simtvf_scalar_fp8_gm_load_and_store_use_byte_bridging():
    @T.prim_func
    def simtvf_fp8_gm_roundtrip(
        In: T.Tensor((32,), "float8_e4m3fn"),
        Out: T.Tensor((32,), "float8_e4m3fn"),
    ):
        with T.Kernel(1), T.SimtVF(threads=32):
            tx = T.get_thread_binding(0)
            val = T.cast(In[tx], "float32") * T.float32(2.0)
            Out[tx] = T.cast(val, "float8_e4m3fn")

    with tilelang.tvm.target.Target("ascend"):
        src = tilelang.lower(simtvf_fp8_gm_roundtrip, target="ascend").kernel_source
    assert "tl::float_e4m3_t::from_bits(*(__gm__ uint8_t*)(In" in src
    assert "((__gm__ uint8_t*)Out)[" in src
    assert ").data;" in src


if __name__ == "__main__":
    tilelang.testing.main()

"""Tests for install_torch_npu_stream_exchange updating pre-cached DLPackExchangeAPI tables."""

import subprocess
import sys
import tilelang.testing


def test_torch_npu_exchange_updates_precached_dlpack_exchange_api():
    code = """
import ctypes
import sys
import types
import torch
import tvm_ffi

assert hasattr(torch.Tensor, "__dlpack_c_exchange_api__")
PyCapsule_GetPointer = ctypes.pythonapi.PyCapsule_GetPointer
PyCapsule_GetPointer.restype = ctypes.c_void_p
PyCapsule_GetPointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
cached_api_ptr = PyCapsule_GetPointer(torch.Tensor.__dlpack_c_exchange_api__, b"dlpack_exchange_api")
assert cached_api_ptr

fake_npu = types.ModuleType("torch_npu")
fake_npu._C = types.SimpleNamespace(_npu_getCurrentRawStream=lambda dev_id: 0xCAFEBEEF + dev_id)
sys.modules["torch_npu"] = fake_npu

from tilelang.ascend.torch_exchange import (
    install_torch_npu_stream_exchange,
    is_torch_npu_stream_exchange_installed,
)
assert install_torch_npu_stream_exchange() is True
assert is_torch_npu_stream_exchange_installed() is True

ptr_size = ctypes.sizeof(ctypes.c_void_p)
fn_ptr = ctypes.c_void_p.from_address(cached_api_ptr + 6 * ptr_size).value
WorkStreamFn = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_int32, ctypes.c_int32, ctypes.POINTER(ctypes.c_void_p))
fn = WorkStreamFn(fn_ptr)

out_npu = ctypes.c_void_p(0)
rc_npu = fn(12, 3, ctypes.byref(out_npu))
assert rc_npu == 0
assert out_npu.value == 0xCAFEBEEF + 3

out_cpu = ctypes.c_void_p(0)
rc_cpu = fn(1, 0, ctypes.byref(out_cpu))
assert rc_cpu == 0
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stdout={proc.stdout}\\nstderr={proc.stderr}"


if __name__ == "__main__":
    tilelang.testing.main()

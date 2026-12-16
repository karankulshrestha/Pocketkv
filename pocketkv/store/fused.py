"""Optional NVRTC scoring for speculative predictions only."""
import ctypes
from functools import lru_cache
from pathlib import Path

import torch

from pocketkv.index.quest import block_scores


def available():
    try:
        from cuda.bindings import driver, nvrtc  # noqa: F401 - both must import
    except ImportError:
        return False
    return True


def _check(result):
    status, *values = result
    if int(status):
        raise RuntimeError(f"CUDA predictor failed: {status}")
    return values[0] if values else None


@lru_cache(maxsize=None)
def _compile(device):
    from cuda.bindings import driver, nvrtc

    src = Path(__file__).with_name("predict.cu").read_bytes()
    major, minor = torch.cuda.get_device_capability(device)
    prog = _check(nvrtc.nvrtcCreateProgram(src, b"predict.cu", 0, [], []))
    try:
        opts = [f"--gpu-architecture=compute_{major}{minor}".encode()]
        rc, = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
        if int(rc):
            log = bytearray(_check(nvrtc.nvrtcGetProgramLogSize(prog)))
            nvrtc.nvrtcGetProgramLog(prog, log)
            raise RuntimeError(log.decode())
        ptx = bytearray(_check(nvrtc.nvrtcGetPTXSize(prog)))
        _check(nvrtc.nvrtcGetPTX(prog, ptx))
    finally:
        nvrtc.nvrtcDestroyProgram(prog)
    module = _check(driver.cuModuleLoadData(ptx))
    return driver, module, _check(driver.cuModuleGetFunction(module, b"score"))


def predictor_scores(q, index, hi):
    batch, heads, dim = q.shape
    low, high = index.kmin, index.kmax
    if (not hi or not q.is_cuda or heads > 32 or q.dtype != torch.bfloat16
            or low.dtype != q.dtype or not low.is_contiguous() or not high.is_contiguous()):
        return block_scores(q, index, hi)
    if (low.device != q.device or high.device != q.device or low.shape != high.shape
            or low.size(0) != batch or low.size(3) != dim or hi > low.size(2)
            or heads % low.size(1) or high.dtype != q.dtype):
        raise ValueError("incompatible prediction index")
    q = q.contiguous()
    out = torch.empty((batch, hi), device=q.device, dtype=torch.float32)
    with torch.cuda.device(q.device):
        driver, _, func = _compile(q.device)
        args = [ctypes.c_void_p(t.data_ptr()) for t in (q, low, high, out)]
        args += [ctypes.c_int(x) for x in (heads, low.size(1), low.size(2), dim)]
        ptrs = (ctypes.c_void_p * len(args))(*(ctypes.addressof(x) for x in args))
        _check(driver.cuLaunchKernel(func, hi, batch, 1, heads * 32, 1, 1, 0,
                                     torch.cuda.current_stream().cuda_stream, ctypes.addressof(ptrs), 0))
    return out

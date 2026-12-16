"""Local diagnostics without downloading a model or running inference."""
import os
import platform
import shutil
import tempfile
from importlib.metadata import version
from pathlib import Path

import torch

from pocketkv.store.native import DEFAULT_BACKEND, NATIVE_BACKEND


def require_gpu():
    if not torch.cuda.is_available() or torch.version.cuda is None:
        raise RuntimeError("CUDA is unavailable. Check the NVIDIA driver and install a CUDA build of PyTorch.")
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("PocketKV needs native BF16 support. Select a compatible NVIDIA GPU.")
    if os.name != "nt" and not hasattr(os, "O_DIRECT"):
        raise RuntimeError("Use Windows, Linux or WSL2 with a filesystem supporting direct I/O.")


def doctor(directory: Path, backend: str = DEFAULT_BACKEND) -> bool:
    from pocketkv.store.ssd_kv import BlockCache, SSDStore

    print(f"{platform.system()} {platform.release()} | Python {platform.python_version()} | "
          f"torch {torch.__version__} | transformers {version('transformers')} | CUDA {torch.version.cuda}")
    ok = True
    try:
        require_gpu()
        free, total = torch.cuda.mem_get_info()
        print(f"{torch.cuda.get_device_name()} | native BF16 | {free/2**30:.2f}/{total/2**30:.2f} GiB free")
        if free < 4 * 2**30:
            print("Low free VRAM for the tested 1.5B model. Close GPU applications before generating.")
    except RuntimeError as exc:
        ok = False
        print(f"GPU check failed. {exc}")
    try:
        print(f"Storage {shutil.disk_usage(directory).free/2**30:.1f} GiB free | backend {backend}")
        with tempfile.TemporaryDirectory(dir=directory) as tmp:
            store = SSDStore(str(Path(tmp) / "probe.bin"), 1, 1, 1, 1, 16, 64, torch.float16)
            try:
                k = torch.ones((1, 1, 16, 64), dtype=torch.float16)
                store.write_blocks(0, k, -k, 0, 1)
                cache = BlockCache(store, 1, "cpu", backend=backend)
                try:
                    slots = cache.acquire(0, [[0]])
                    data = cache.pool[slots][0, 0]
                    if not torch.equal(data, torch.stack((k[0], -k[0]))):
                        raise RuntimeError("direct I/O read-back mismatch")
                finally:
                    cache.close()
            finally:
                store.close()
        print("Storage passed a 4 KiB write and read-back.")
    except Exception as exc:
        print(f"Storage check failed. {exc}")
        if backend == NATIVE_BACKEND:
            print("Check the native compiler and libraries listed in the installation guide.")
        return False
    return ok

"""Build platform-specific C++ readers outside the source tree."""
import hashlib
import importlib.util
import os
import subprocess
import sys
import sysconfig
import tempfile
from functools import lru_cache
from pathlib import Path

import torch

NATIVE_BACKEND = "overlapped" if os.name == "nt" else "uring"
DEFAULT_BACKEND = "overlapped" if os.name == "nt" else "python"


def _build_windows(src, output):
    from setuptools._distutils.ccompiler import new_compiler

    compiler = new_compiler(compiler="msvc")
    includes = [sysconfig.get_path("include"), str(Path(torch.__file__).parent / "include")]
    objects = compiler.compile([str(src)], output_dir=str(output.parent), include_dirs=includes,
                               extra_postargs=["/std:c++17", "/EHsc", "/utf-8"])
    compiler.link_shared_object(objects, str(output), library_dirs=[str(Path(sys.prefix) / "libs")],
                                extra_postargs=[f"/IMPLIB:{output.with_suffix('.lib')}"])


@lru_cache(maxsize=1)
def load_native():
    cache = Path.home() / ".cache" / "pocketkv"
    cache.mkdir(parents=True, exist_ok=True)
    src = Path(__file__).with_name(NATIVE_BACKEND + ".cpp")
    prefix = Path(os.environ.get("LIBURING_PREFIX", cache / "liburing/usr"))
    flags = ["-std=c++17", "-O3", "-fPIC", "-shared", "-Wall",
             "-I" + sysconfig.get_path("include"),
             "-I" + str(Path(torch.__file__).parent / "include")]
    if os.name != "nt" and (prefix / "include/liburing.h").exists():
        lib = prefix / "lib" / sysconfig.get_config_var("MULTIARCH")
        if not lib.exists():
            lib = prefix / "lib"
        flags += [f"-I{prefix}/include", f"-L{lib}", f"-Wl,-rpath,{lib}"]
    code = src.read_bytes() + src.with_name("cache.hpp").read_bytes()
    key = hashlib.sha256(code + repr(flags).encode()).hexdigest()[:16]
    target = cache / (key + sysconfig.get_config_var("EXT_SUFFIX"))
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            output = Path(tmp) / target.name
            if os.name == "nt":
                _build_windows(src, output)
            else:
                subprocess.run([os.environ.get("CXX", "g++"), *flags, str(src), "-luring", "-o", str(output)],
                               check=True)
            output.replace(target)
    spec = importlib.util.spec_from_file_location("_pocketkv_" + NATIVE_BACKEND, target)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class NativeRead:
    def __init__(self, reader, group, entries):
        self.reader, self.group = reader, group
        reader.submit(group, entries)

    def done(self):
        return self.reader.done(self.group)

    def result(self):
        self.reader.wait(self.group)


if __name__ == "__main__":
    print(load_native().__file__)

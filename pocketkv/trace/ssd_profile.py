"""Windows-native NVMe read profile for the simulator (standard library only).

Measures the completion time of a batch of n concurrent random reads (all
issued, then all waited on), using unbuffered overlapped I/O
(FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED) so the OS page cache never
serves a read. Run with Windows Python, not WSL (WSL disk I/O is virtualized):

  python pocketkv\\trace\\ssd_profile.py --file C:\\Users\\<you>\\pocketkv_data\\ssd_test.bin ^
      --size-gb 4 --out ssd_profile_windows.json

The test file is filled with random bytes once: SSDs answer reads of never-written
(trimmed) blocks without touching flash, which would make latency look too low.
"""
from __future__ import annotations

import argparse
import ctypes as C
import ctypes.wintypes as W
import json
import os
import random
import statistics
import time

GENERIC_READ = 0x80000000
FILE_SHARE_READ = 0x1
OPEN_EXISTING = 3
FILE_FLAG_NO_BUFFERING = 0x20000000
FILE_FLAG_OVERLAPPED = 0x40000000
ERROR_IO_PENDING = 997
MEM_COMMIT_RESERVE = 0x3000
PAGE_READWRITE = 0x04
INVALID_HANDLE = C.c_void_p(-1).value


class OVERLAPPED(C.Structure):
    _fields_ = [("Internal", C.c_void_p), ("InternalHigh", C.c_void_p),
                ("Offset", W.DWORD), ("OffsetHigh", W.DWORD), ("hEvent", W.HANDLE)]


def _kernel32():
    k = C.WinDLL("kernel32", use_last_error=True)
    k.CreateFileW.restype = W.HANDLE
    k.CreateFileW.argtypes = [W.LPCWSTR, W.DWORD, W.DWORD, C.c_void_p, W.DWORD, W.DWORD, W.HANDLE]
    k.ReadFile.restype = W.BOOL
    k.ReadFile.argtypes = [W.HANDLE, C.c_void_p, W.DWORD, C.POINTER(W.DWORD), C.POINTER(OVERLAPPED)]
    k.GetOverlappedResult.restype = W.BOOL
    k.GetOverlappedResult.argtypes = [W.HANDLE, C.POINTER(OVERLAPPED), C.POINTER(W.DWORD), W.BOOL]
    k.CreateEventW.restype = W.HANDLE
    k.CreateEventW.argtypes = [C.c_void_p, W.BOOL, W.BOOL, W.LPCWSTR]
    k.VirtualAlloc.restype = C.c_void_p
    k.VirtualAlloc.argtypes = [C.c_void_p, C.c_size_t, W.DWORD, W.DWORD]
    k.CloseHandle.argtypes = [W.HANDLE]
    return k


def ensure_file(path: str, size_gb: float, *, overwrite: bool = False) -> int:
    size = int(size_gb * 2**30) // (1 << 20) * (1 << 20)
    if size <= 0:
        raise ValueError("test file must be at least 1 MiB")
    if os.path.lexists(path):
        if os.path.islink(path) or not os.path.isfile(path):
            raise ValueError("choose a regular test file")
        if os.path.getsize(path) >= size:
            return os.path.getsize(path)
        if not overwrite:
            raise FileExistsError("test file is too small, choose a new file or pass --overwrite")
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    print(f"writing {size / 2**30:.1f} GiB of random data to {path} ...", flush=True)
    chunk = os.urandom(min(size, 64 << 20))
    with open(path, "wb" if overwrite else "xb") as f:
        for offset in range(0, size, len(chunk)):
            i = (offset // len(chunk)) % 7
            f.write((chunk[i:] + chunk[:i])[:size-offset])
        f.flush()
        os.fsync(f.fileno())
    return size


class Reader:
    def __init__(self, path: str, max_batch: int, max_bytes: int):
        self.k = _kernel32()
        self.h = self.k.CreateFileW(path, GENERIC_READ, FILE_SHARE_READ, None, OPEN_EXISTING,
                                    FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, None)
        if self.h in (None, INVALID_HANDLE):
            raise OSError(C.get_last_error(), "CreateFileW failed")
        self.buf = self.k.VirtualAlloc(None, max_batch * max_bytes, MEM_COMMIT_RESERVE, PAGE_READWRITE)
        self.ovs = [OVERLAPPED() for _ in range(max_batch)]
        for ov in self.ovs:
            ov.hEvent = self.k.CreateEventW(None, True, False, None)
        self.max_bytes = max_bytes

    def batch(self, offsets: list[int], nbytes: int) -> float:
        """Issue every read, then wait for all. Returns seconds from first issue to last completion."""
        k, done = self.k, W.DWORD()
        t0 = time.perf_counter_ns()
        for i, off in enumerate(offsets):
            ov = self.ovs[i]
            ov.Internal = ov.InternalHigh = None
            ov.Offset, ov.OffsetHigh = off & 0xFFFFFFFF, off >> 32
            if not k.ReadFile(self.h, self.buf + i * self.max_bytes, nbytes, None, C.byref(ov)):
                err = C.get_last_error()
                if err != ERROR_IO_PENDING:
                    raise OSError(err, "ReadFile failed")
        for i in range(len(offsets)):
            if not k.GetOverlappedResult(self.h, C.byref(self.ovs[i]), C.byref(done), True):
                raise OSError(C.get_last_error(), "GetOverlappedResult failed")
        return (time.perf_counter_ns() - t0) / 1e9

    def close(self) -> None:
        self.k.CloseHandle(self.h)


def device_ceiling(path: str, size: int, kib: int, batch: int, threads_list: list[int], seconds: float = 2.0):
    """Aggregate throughput with several issuing threads (ctypes drops the GIL in Win32 calls).

    If throughput grows with threads, single-thread numbers are bound by issue overhead,
    not by the SSD; the device's per-read cost is then at most 1 / (best IOPS).
    """
    import threading
    out = []
    for nt in threads_list:
        counts = [0] * nt
        stop = time.perf_counter() + seconds

        def worker(i):
            rd, rng, nbytes = Reader(path, batch, kib * 1024), random.Random(i), kib * 1024
            slots = size // nbytes
            while time.perf_counter() < stop:
                rd.batch([rng.randrange(slots) * nbytes for _ in range(batch)], nbytes)
                counts[i] += batch
            rd.close()

        ts = [threading.Thread(target=worker, args=(i,)) for i in range(nt)]
        t0 = time.perf_counter()
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        iops = sum(counts) / (time.perf_counter() - t0)
        out.append(dict(block_kib=kib, batch=batch, threads=nt, iops=iops, gbps=iops * kib * 1024 / 1e9))
        print(f"ceiling {kib:3d} KiB batch={batch} threads={nt:2d}: {iops / 1e3:7.1f} K IOPS  "
              f"{iops * kib * 1024 / 1e9:5.2f} GB/s", flush=True)
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--file", required=True)
    ap.add_argument("--overwrite", action="store_true", help="replace an undersized test file")
    ap.add_argument("--size-gb", type=float, default=4.0)
    ap.add_argument("--block-kib", nargs="+", type=int, default=[4, 16, 64])
    ap.add_argument("--batches", nargs="+", type=int, default=[1, 4, 16, 64, 128, 256])
    ap.add_argument("--reads", type=int, default=6000, help="approximate reads per (block, batch) point")
    ap.add_argument("--ceiling-threads", nargs="+", type=int, default=[1, 2, 4, 8])
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    size = ensure_file(args.file, args.size_gb, overwrite=args.overwrite)
    ceiling = []
    for kib in args.block_kib:
        ceiling += device_ceiling(args.file, size, kib, 64, args.ceiling_threads)
    rd = Reader(args.file, max(args.batches), max(args.block_kib) * 1024)
    rng = random.Random(0)
    rows = []
    for kib in args.block_kib:
        nbytes = kib * 1024
        n_slots = size // nbytes
        for n in args.batches:
            reps = max(30, args.reads // n)
            for _ in range(5):  # warm-up
                rd.batch([rng.randrange(n_slots) * nbytes for _ in range(n)], nbytes)
            lat = sorted(rd.batch([rng.randrange(n_slots) * nbytes for _ in range(n)], nbytes)
                         for _ in range(reps))
            p50, p99 = statistics.median(lat), lat[int(0.99 * (len(lat) - 1))]
            row = dict(block_kib=kib, batch=n, reps=reps, p50_us=p50 * 1e6, p99_us=p99 * 1e6,
                       mean_us=statistics.fmean(lat) * 1e6, gbps=n * nbytes / statistics.fmean(lat) / 1e9)
            rows.append(row)
            print(f"{kib:3d} KiB  batch={n:4d}  p50={row['p50_us']:8.1f} us  p99={row['p99_us']:8.1f} us  "
                  f"{row['gbps']:5.2f} GB/s", flush=True)
    rd.close()
    with open(args.out, "w") as fh:
        json.dump(dict(file=args.file, size=size, method="win32 overlapped NO_BUFFERING", rows=rows,
                       ceiling=ceiling), fh, indent=1)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

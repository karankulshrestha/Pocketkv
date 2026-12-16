"""SSD KV tier with unbuffered reads and a demand-only GPU LRU.

Layout: one record per (layer, request, block) = K and V of that block,
[2, Hkv, block_size, D] in the model dtype (16 KiB for Qwen2.5-1.5B), at
offset ((layer * B + request) * max_blocks + block) * record_bytes.

Python workers or native async queues read into aligned, pinned host buffers.
Each layer has its own speculative staging area. Only demanded blocks use VRAM.
"""
from __future__ import annotations

import ctypes
import os
import shutil
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import torch

from pocketkv.store.native import DEFAULT_BACKEND, NATIVE_BACKEND, NativeRead, load_native

ALIGN = 4096


def _aligned(nbytes: int, pin: bool) -> torch.Tensor:
    raw = torch.empty(nbytes + ALIGN, dtype=torch.uint8, pin_memory=pin)
    off = (-raw.data_ptr()) % ALIGN
    return raw[off: off + nbytes]  # the slice keeps raw's storage alive


def _mv(t: torch.Tensor) -> memoryview:
    return memoryview((ctypes.c_char * t.numel()).from_address(t.data_ptr())).cast("B")


class SSDStore:
    def __init__(self, path: str, n_layers: int, batch: int, max_blocks: int, n_kv: int,
                 block_size: int, head_dim: int, dtype: torch.dtype, *, overwrite: bool = False):
        self.L, self.B, self.NB = n_layers, batch, max_blocks
        self.rec_shape = (2, n_kv, block_size, head_dim)
        self.rec = 2 * n_kv * block_size * head_dim * torch.finfo(dtype).bits // 8
        if self.rec % ALIGN:
            raise ValueError("KV record must be a multiple of 4 KiB for direct I/O")
        self.bs, self.dtype = block_size, dtype
        parent = os.path.dirname(os.path.abspath(path))
        os.makedirs(parent, exist_ok=True)
        size = n_layers * batch * max_blocks * self.rec
        if os.path.lexists(path) and (not overwrite or os.path.islink(path) or not os.path.isfile(path)):
            raise FileExistsError(f"Choose a new KV file or explicitly allow overwrite of a regular file: {path}")
        if shutil.disk_usage(parent).free < size:
            raise OSError(f"Insufficient space for a {size / 2**20:.1f} MiB KV file in {parent}")
        if os.name == "nt":
            self.fd = load_native().File(os.path.abspath(path), overwrite)
        else:
            flags = os.O_RDWR | os.O_CREAT | os.O_DIRECT | os.O_NOFOLLOW
            self.fd = os.open(path, flags if overwrite else flags | os.O_EXCL, 0o600)
        try:
            self.resize(size)
            self.wbuf = _aligned(batch * max_blocks * self.rec, pin=False)
        except Exception:
            self.close()
            raise
        self.bytes_written = 0

    def resize(self, size: int) -> None:
        if os.name == "nt":
            self.fd.resize(size)
        else:
            os.ftruncate(self.fd, size)

    def offset(self, layer: int, r: int, b: int) -> int:
        return ((layer * self.B + r) * self.NB + b) * self.rec

    def write_blocks(self, layer: int, k: torch.Tensor, v: torch.Tensor, b0: int, b1: int,
                     *, src_token: int | None = None) -> None:
        """Write blocks [b0, b1) for every request in this layer. k, v: [B, Hkv, T, D] on GPU."""
        nb = b1 - b0
        if nb <= 0:
            return
        B, H, _, D = k.shape
        start = b0 * self.bs if src_token is None else src_token
        sl = slice(start, start + nb * self.bs)
        kk = k[:, :, sl].unflatten(2, (nb, self.bs)).permute(0, 2, 1, 3, 4)  # [B, nb, H, bs, D]
        vv = v[:, :, sl].unflatten(2, (nb, self.bs)).permute(0, 2, 1, 3, 4)
        host = self.wbuf[: B * nb * self.rec].view(self.dtype).view(B, nb, 2, H, self.bs, D)
        host.copy_(torch.stack([kk, vv], dim=2))
        mv = _mv(self.wbuf)
        for r in range(B):
            lo, n, off = r * nb * self.rec, nb * self.rec, self.offset(layer, r, b0)
            if os.name == "nt":
                self.fd.write(self.wbuf.data_ptr() + lo, n, off)
                continue
            done = 0
            while done < n:
                written = os.pwrite(self.fd, mv[lo + done: lo + n], off + done)
                if not written:
                    raise OSError("zero-length KV write")
                done += written
        self.bytes_written += B * nb * self.rec

    def close(self) -> None:
        if os.name == "nt":
            self.fd.close()
        elif self.fd >= 0:
            os.close(self.fd)
            self.fd = -1


class BlockCache:
    """Shared GPU LRU. Prefetch reads never evict a GPU-resident block."""

    def __init__(self, store: SSDStore, n_slots: int, device: str, hi_threads: int = 16, lo_threads: int = 8,
                 *, backend: str = DEFAULT_BACKEND, prefetch_limit: int | None = 8):
        if backend not in (DEFAULT_BACKEND, NATIVE_BACKEND):
            raise ValueError(f"unsupported platform backend {backend!r}")
        if prefetch_limit is not None and prefetch_limit < 0:
            raise ValueError("prefetch_limit must be nonnegative or None")
        self.store, self.P, self.device = store, n_slots, device
        self.backend, self.prefetch_limit = backend, prefetch_limit
        # One demand scratch row per request, plus one speculative row per
        # request and layer. Never overwrite an in-flight buffer on reset.
        self.width = n_slots // (store.L * store.B)
        if self.width < 1:
            raise ValueError("cache needs at least one slot per layer and request")
        self.limit = self.width if prefetch_limit is None else min(prefetch_limit, self.width)
        self.demand_size = self.width * store.B
        count = self.demand_size + self.limit * store.L * store.B
        self.staging = _aligned(count * store.rec, pin=torch.device(device).type == "cuda")
        self.staging_t = self.staging.view(store.dtype).view(count, *store.rec_shape)
        self.n_hi, self.n_lo = hi_threads, lo_threads
        self.policy = None
        self.copy_stream = None
        self.ready = {}
        if backend == NATIVE_BACKEND:
            self.policy = load_native().SlotCache(n_slots, store.L, store.B, store.NB, self.width, self.limit)
            if self.staging.is_pinned():
                self.copy_stream = torch.cuda.Stream(device=device)
            reader = load_native().Reader
            args = (store.fd, self.staging.data_ptr(), store.rec, count)
            self.hi = reader(*args, 1)
            self.lo = reader(*args, store.L)
        else:
            mv = _mv(self.staging)
            self.slot_mv = [mv[i * store.rec:(i + 1) * store.rec] for i in range(count)]
            self.hi = ThreadPoolExecutor(hi_threads, thread_name_prefix="kv-hi")
            self.lo = ThreadPoolExecutor(lo_threads, thread_name_prefix="kv-lo")
        self.tmp = None
        self.pending = {}
        self.groups = {}
        self.reset()

    def allocate_pool(self) -> None:
        self.pool = torch.empty((self.P, *self.store.rec_shape), dtype=self.store.dtype, device=self.device)

    @staticmethod
    def _finish(jobs):
        # Drain every writer even if an earlier read failed.
        error = None
        for job in jobs:
            try:
                job.result()
            except Exception as exc:
                error = exc
        if error is not None:
            raise error

    def drain(self):
        jobs = [job for group in self.groups.values() for job in group]
        self.groups.clear()
        self.pending.clear()
        if self.copy_stream is not None:
            self.copy_stream.synchronize()
        self.ready.clear()
        self._finish(jobs)

    @property
    def map(self):
        return self.policy.snapshot() if self.policy is not None else self._map

    def reset(self) -> None:
        self.drain()
        self._failed = False
        self.pool = None  # no GPU slot pool in VRAM-reference mode or during prefill
        self._map = OrderedDict()
        if self.policy is not None:
            self.policy.reset()
        self.stats = dict(hits=0, corrective=0, prefetch_reads=0, prefetch_hits=0, prefetch_late=0,
                          io_wait_s=0.0, upload_s=0.0, evicted_unused=0, h2d_blocks=0, early_h2d_blocks=0, early_h2d_hits=0)

    def _read(self, items: list, pool, n_threads: int) -> dict:
        """Submit a single layer's [(key, staging slot)] and return slot -> read handle."""
        if not items:
            return {}
        st = self.store
        if self.backend == NATIVE_BACKEND:
            group = items[0][0][0] if pool is self.lo else 0
            job = NativeRead(pool, group, [(st.offset(*key), slot) for key, slot in items])
            return {slot: job for _, slot in items}

        runs = []
        for (layer, r, b), slot in sorted(items):
            if runs and runs[-1][0] == (layer, r) and runs[-1][1] + len(runs[-1][2]) == b and len(runs[-1][2]) < 1024:
                runs[-1][2].append(slot)
            else:
                runs.append(((layer, r), b, [slot]))

        def work(chunk):
            for (layer, r), b, slots in chunk:
                n = os.preadv(st.fd, [self.slot_mv[s] for s in slots], st.offset(layer, r, b))
                if n != len(slots) * st.rec:
                    raise OSError(f"short KV read at layer {layer}, request {r}, block {b}")

        out = {}
        for i in range(min(n_threads, len(runs))):
            chunk = runs[i::n_threads]
            f = pool.submit(work, chunk)
            for _, _, slots in chunk:
                for slot in slots:
                    out[slot] = f
        return out

    def _python_predict(self, layer, rows):
        items = []
        for r, row in enumerate(rows):
            start = self.demand_size + (layer * self.store.B + r) * self.limit
            used = 0
            for b in row:
                key = (layer, r, b)
                if key in self._map:
                    continue
                items.append((key, start + used))
                used += 1
                if used == self.limit:
                    break
        return items

    def prefetch(self, layer: int, rows: list) -> None:
        """Issue only the highest-ranked missing blocks, up to the per-request cap."""
        if not self.limit:
            return
        self._finish(self.groups.pop(layer, ()))
        items = self.policy.predict(layer, rows) if self.policy is not None else self._python_predict(layer, rows)
        jobs = self._read(items, self.lo, self.n_lo)
        self.groups[layer] = set(jobs.values())
        if self.policy is None:
            self.pending[layer] = {key: (slot, jobs[slot]) for key, slot in items}
        elif items:
            self.pending[layer] = items[-1][1] + 1
        self.stats["prefetch_reads"] += len(items)

    def promote(self, layer: int) -> None:
        """While the source layer computes, upload completed predictions on a copy stream."""
        if self.copy_stream is None or layer not in self.pending or layer in self.ready:
            return
        jobs = self.groups[layer]
        if not all(job.done() for job in jobs):
            return
        self._finish(jobs)
        first = self.demand_size + layer * self.store.B * self.limit
        stop = self.pending[layer]
        with torch.cuda.stream(self.copy_stream):
            buf = self.staging_t[first:stop].to(self.device, non_blocking=True)
            self.ready[layer] = (first, buf, self.copy_stream.record_event())
        self.stats["early_h2d_blocks"] += stop - first

    def _python_plan(self, layer, rows):
        keys = [(layer, r, b) for r, row in enumerate(rows) for b in row]
        if len(keys) > self.demand_size:
            raise ValueError("selection exceeds the demand buffer")
        spec = self.pending.pop(layer, {})
        missing, upload, sources, waits = [], [], [], set()
        absent = []
        for key in keys:
            if key in self._map:
                self._map.move_to_end(key)
            else:
                absent.append(key)
        for key in absent:
            slot = len(self._map) if len(self._map) < self.P else self._map.popitem(last=False)[1]
            self._map[key] = slot
            upload.append(slot)
            if key in spec:
                src, job = spec.pop(key)
                waits.add(job)
                if not job.done():
                    self.stats["prefetch_late"] += 1
            else:
                src = len(missing)
                missing.append((key, src))
            sources.append(src)
        return [self._map[k] for k in keys], missing, upload, sources, len(spec), waits

    def acquire(self, layer: int, rows: list) -> torch.Tensor:
        # Both planners reserve slots before reading. A failed read or upload
        # invalidates the planned mapping until reset drains all outstanding I/O.
        if self._failed:
            raise RuntimeError("Cache read failed earlier. Reset the engine before retrying.")
        try:
            return self._acquire(layer, rows)
        except BaseException:
            self._failed = True
            raise

    def _acquire(self, layer: int, rows: list) -> torch.Tensor:
        if self.pool is None:
            self.allocate_pool()
        ready = self.ready.pop(layer, None)
        if self.policy is None:
            slots, missing, upload, sources, unused, waits = self._python_plan(layer, rows)
        else:
            slots, missing, upload, sources, unused = self.policy.acquire(layer, rows)
            self.pending.pop(layer, None)
            waits = set()
            n_spec = len(upload) - len(missing)
            if n_spec and ready is None:
                waits.update(self.groups[layer])
                if not all(j.done() for j in waits):
                    self.stats["prefetch_late"] += n_spec
        self.stats["hits"] += len(slots) - len(upload)
        self.stats["prefetch_hits"] += len(upload) - len(missing)
        self.stats["evicted_unused"] += unused
        self.stats["corrective"] += len(missing)
        waits.update(self._read(missing, self.hi, self.n_hi).values())
        if waits:
            t0 = time.perf_counter()
            self._finish(waits)
            self.stats["io_wait_s"] += time.perf_counter() - t0
        if ready is not None:
            first, buf, event = ready
            current = torch.cuda.current_stream(self.device)
            current.wait_event(event)
            buf.record_stream(current)
        if upload:
            t0 = time.perf_counter()
            if ready is not None and len(upload) != len(missing):
                # Demand records are packed consecutively. Speculative records
                # already on the device follow them in the combined buffer.
                m = len(missing)
                data = self.staging_t[:m].to(self.device, non_blocking=True)
                combined = torch.cat((data, buf))
                take = [s if s < m else m + s - first for s in sources]
                data = combined.index_select(0, self._gpu_ids(take))
                self.stats["early_h2d_hits"] += len(upload) - m
            elif len(missing) == len(upload):
                data = self.staging_t[:len(upload)].to(self.device, non_blocking=True)
            else:
                if self.tmp is None:
                    self.tmp = torch.empty_like(self.staging_t[:self.demand_size],
                                                pin_memory=self.staging.is_pinned())
                torch.index_select(self.staging_t, 0, torch.tensor(sources), out=self.tmp[:len(upload)])
                data = self.tmp[:len(upload)].to(self.device, non_blocking=True)
            self.pool.index_copy_(0, self._gpu_ids(upload), data)
            self.stats["h2d_blocks"] += len(upload)
            self.stats["upload_s"] += time.perf_counter() - t0
        return self._gpu_ids(slots).view(len(rows), -1)

    def _gpu_ids(self, ids):
        return torch.tensor(ids, dtype=torch.long).to(self.device, non_blocking=True)

    def close(self) -> None:
        try:
            self.drain()
        finally:
            for pool in (self.hi, self.lo):
                if self.backend == NATIVE_BACKEND:
                    pool.close()
                else:
                    pool.shutdown()

"""Demand-only KV replay with a shared GPU LRU and an optional host read cache."""
import argparse
import json
from collections import OrderedDict
from pathlib import Path

import numpy as np

from pocketkv.sim.simulator import SSDModel


class LRU:
    def __init__(self, capacity):
        self.capacity = capacity
        self.resident = OrderedDict()

    def hit(self, key):
        if key not in self.resident:
            return False
        self.resident.move_to_end(key)
        return True

    def admit(self, key):
        if self.capacity:
            self.resident[key] = None
            if len(self.resident) > self.capacity:
                self.resident.popitem(last=False)


class ARC:
    """Adaptive Replacement Cache with two resident lists and two ghost lists."""
    def __init__(self, capacity):
        self.capacity = capacity
        self.target = 0
        self.recent, self.frequent = OrderedDict(), OrderedDict()
        self.recent_ghost, self.frequent_ghost = OrderedDict(), OrderedDict()

    def hit(self, key):
        if key in self.recent:
            del self.recent[key]
            self.frequent[key] = None
        elif key in self.frequent:
            self.frequent.move_to_end(key)
        else:
            return False
        return True

    def _replace(self, from_frequent_ghost):
        size = len(self.recent)
        if size and (size > self.target or (from_frequent_ghost and size == self.target)):
            victim, _ = self.recent.popitem(last=False)
            self.recent_ghost[victim] = None
        else:
            victim, _ = self.frequent.popitem(last=False)
            self.frequent_ghost[victim] = None

    def admit(self, key):
        cap = self.capacity
        if cap == 0:
            return
        recent, frequent = self.recent_ghost, self.frequent_ghost
        if key in recent or key in frequent:
            from_frequent = key in frequent
            if from_frequent:
                self.target = max(0, self.target - max(1, len(recent) // len(frequent)))
            else:
                self.target = min(cap, self.target + max(1, len(frequent) // len(recent)))
            self._replace(from_frequent)
            ghost = frequent if from_frequent else recent
            del ghost[key]
            self.frequent[key] = None
            return
        recent_total = len(self.recent) + len(recent)
        if recent_total == cap:
            if len(self.recent) == cap:
                self.recent.popitem(last=False)
            else:
                recent.popitem(last=False)
                self._replace(False)
        elif (total := recent_total + len(self.frequent) + len(frequent)) >= cap:
            if total == 2 * cap:
                frequent.popitem(last=False)
            self._replace(False)
        self.recent[key] = None


def replay(own, gpu_blocks, ram_blocks, policy="lru", block_bytes=16384, ssd=None):
    """Replay recorded own[step, layer, request, rank], starting with cold caches."""
    if own.ndim != 4 or min(own.shape[:3]) < 1 or own.dtype.kind not in "iu":
        raise ValueError("expected integer own[steps, layers, requests, ranks]")
    if min(gpu_blocks, ram_blocks) < 0 or block_bytes < 1 or policy not in ("lru", "arc"):
        raise ValueError("check cache capacities, block size and RAM policy")
    ssd = ssd or illustrative_ssd(block_bytes)
    gpu = LRU(gpu_blocks)
    ram = ARC(ram_blocks) if policy == "arc" else LRU(ram_blocks)
    demands = gpu_hits = ram_hits = ssd_reads = 0
    stall_us = 0.0
    for step in own:
        for layer, rows in enumerate(step):
            keys = [(request, layer, block) for request, row in enumerate(rows)
                    for block in sorted(set(row.tolist())) if block >= 0]
            # Resolve the whole selection before fills can displace a hit in this batch.
            misses = [key for key in keys if not gpu.hit(key)]
            reads = [key for key in misses if not ram.hit(key)]
            for key in reads:
                ram.admit(key)
            for key in misses:
                gpu.admit(key)
            hits = len(misses) - len(reads)
            demands += len(keys)
            gpu_hits += len(keys) - len(misses)
            ram_hits += hits
            ssd_reads += len(reads)
            stall_us += ssd.latency(len(reads)) + hits * ssd.h2d_us
    return dict(policy=policy, gpu_blocks=gpu_blocks, ram_blocks=ram_blocks,
                gpu_cache_bytes=gpu_blocks * block_bytes, ram_cache_bytes=ram_blocks * block_bytes,
                demands=demands, gpu_hits=gpu_hits, ram_hits=ram_hits, ssd_reads=ssd_reads,
                ssd_read_bytes=ssd_reads * block_bytes, h2d_bytes=(demands - gpu_hits) * block_bytes,
                gpu_evictions=max(0, demands - gpu_hits - gpu_blocks) if gpu_blocks else 0,
                ram_evictions=max(0, ssd_reads - ram_blocks) if ram_blocks else 0,
                estimated_stall_us_per_step=round(stall_us / len(own), 2))


def illustrative_ssd(block_bytes):
    return SSDModel(a_us=80, b_us=10, h2d_us=1.4 * block_bytes / 16384, name="illustrative")


def demo():
    # Reuse one block every step. Warm a rotating set before each sequential scan.
    return np.array([[[[0, 1 + step % 4 + 4 * (step >= 32), 16 + step if step % 32 >= 8 else -1]]]
                     for step in range(64)], dtype=np.int32)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="pocketkv simulate", description=__doc__)
    parser.add_argument("--trace", type=Path, help="PocketKV NPZ recording (default: synthetic demo)")
    parser.add_argument("--gpu-blocks", type=int, default=3, help="GPU demand-cache slots")
    parser.add_argument("--ram-blocks", type=int, default=6, help="RAM cache slots")
    parser.add_argument("--block-bytes", type=int, default=16384)
    parser.add_argument("--policy", choices=["compare", "lru", "arc"], default="compare")
    parser.add_argument("--ssd-profile", type=Path, help="measured SSD profile for this block size")
    args = parser.parse_args(argv)
    try:
        own = demo()
        if args.trace:
            with np.load(args.trace, allow_pickle=False) as trace:
                own = trace["own"]
        ssd = illustrative_ssd(args.block_bytes)
        if args.ssd_profile:
            if args.block_bytes % 1024:
                raise ValueError("profile block size must be a whole KiB")
            ssd = SSDModel.fit(args.ssd_profile, args.block_bytes // 1024, h2d_us=ssd.h2d_us)
        configs = [(args.ram_blocks, args.policy)]
        if args.policy == "compare":
            configs = [(0, "lru"), (args.ram_blocks, "lru"), (args.ram_blocks, "arc")]
        results = [replay(own, args.gpu_blocks, cap, policy, args.block_bytes, ssd)
                   for cap, policy in configs]
    except (KeyError, OSError, ValueError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(dict(trace=str(args.trace or "synthetic"), steps=len(own),
                          block_bytes=args.block_bytes, ssd=vars(ssd), results=results), indent=2))

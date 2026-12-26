"""Trace-driven simulator of SSD KV prefetching during batched decode.

Per decode step and layer j, in GPU time order:
  1. at layer j's A point: issue prefetches whose source tap is "?A" at layer j
  2. at layer j's S point (exact selection ready): blocks of the layer's own top-k
     that are absent from the GPU cache, plus needed prefetches still in flight, go
     out as one high-priority batch (corrective reads jump the prefetch queue);
     attention waits for every needed block, and the wait shifts all later work
  3. at layer j's M point: issue prefetches whose source tap is "?M" at layer j
Prefetches start after one selection pass (sel_us) on a side stream; we assume
that pass overlaps model compute (as MFlashKV and Janus do) and charge no compute.
The cache is one exact LRU shared by all layers and requests (MFlashKV Sec. 6).
Selection is always exact, so every policy reads exactly the same KV for attention:
policies differ only in stall time and SSD traffic (lossless by construction).
"""
from __future__ import annotations

import json
import os
from collections import OrderedDict, defaultdict
from dataclasses import dataclass, replace

import numpy as np


# ----------------------------------------------------------------------------- SSD
@dataclass(frozen=True)
class SSDModel:
    a_us: float  # fixed latency of a batch
    b_us: float  # device time per read (inverse IOPS at this block size)
    sync_us: float = 30.0  # GPU->CPU miss-list handoff + submission, per batch (CPU-initiated I/O)
    h2d_us: float = 1.4  # host->GPU copy per 16 KiB block (~12 GB/s)
    name: str = "measured"

    @classmethod
    def fit(cls, ssd_json: str, block_kib: int = 16, **kw) -> "SSDModel":
        with open(ssd_json, encoding="utf-8") as profile:
            rows = [r for r in json.load(profile)["rows"] if r["block_kib"] == block_kib]
        if len({r["batch"] for r in rows}) < 2:
            raise ValueError(f"SSD profile needs two different batch sizes at {block_kib} KiB")
        n = np.array([r["batch"] for r in rows], float)
        lat = np.array([r["p50_us"] for r in rows], float)
        b, a = np.polyfit(n, lat, 1)
        return cls(a_us=max(float(a), 1.0), b_us=max(float(b), 0.1), **kw)

    def scaled(self, name: str, a: float = 1.0, b: float = 1.0) -> "SSDModel":
        return replace(self, a_us=self.a_us * a, b_us=self.b_us * b, name=name)

    def latency(self, n: int) -> float:
        """Idle-device latency of a batch of n reads, as the GPU sees it."""
        return 0.0 if n <= 0 else self.sync_us + self.a_us + n * (self.b_us + self.h2d_us)


class Device:
    """Two-priority queueing SSD. Batches overlap their fixed latency but share throughput.

    Corrective reads (hi) go ahead of every queued prefetch read (lo): a hi batch waits
    only for earlier hi work and pushes each unfinished lo batch back by its own device
    time. Every lo batch owns one shared arrival cell ([finish_us]) that the cache entries
    of its blocks point at, so pushing a batch back is O(1) rather than O(blocks).
    """

    def __init__(self, m: SSDModel):
        self.m = m
        self.busy = self.busy_hi = 0.0
        self.pending: list[list] = []  # arrival cells of unfinished lo batches
        self.log: list[tuple] = []  # (n, latency seen by submitter, hi)
        self.now = 0.0  # latest submission time (us)

    def submit(self, t: float, n: int, hi: bool = False) -> list:
        """Queue n block reads at time t; returns the batch's arrival cell [finish_us]."""
        if n <= 0:
            return [t]
        m = self.m
        self.now = max(self.now, t)
        work = n * m.b_us
        if hi:
            start = max(t + m.sync_us, self.busy_hi)
            self.busy_hi = start + work
            self.busy = self.busy + work if self.busy > start else max(self.busy, self.busy_hi)
            self.pending = [c for c in self.pending if c[0] > t]
            for c in self.pending:
                if c[0] > start:
                    c[0] += work
        else:
            start = max(t + m.sync_us, self.busy, self.busy_hi)
            self.busy = start + work
        cell = [start + m.a_us + n * (m.b_us + m.h2d_us)]
        if not hi:
            self.pending.append(cell)
        self.log.append((n, cell[0] - t, hi))
        return cell


# ----------------------------------------------------------------------------- inputs
@dataclass
class Timeline:
    """Per-layer GPU event times for one decode step, microseconds from step start."""
    A: np.ndarray
    S: np.ndarray
    M: np.ndarray
    E: np.ndarray
    end: float
    sel_us: float  # one selection pass (qkv + block scoring + top-k)
    label: str = ""

    @classmethod
    def from_profile(cls, profile_json: str, batch: int, context: int) -> "Timeline":
        rows = [r for r in json.load(open(profile_json))["rows"] if r["attn"] == "sparse"]
        r = min(rows, key=lambda r: (abs(np.log2(r["batch"] / batch)), abs(np.log2(r["context"] / context))))
        A, S, M, E = (np.asarray(r[p]) * 1e3 for p in "ASME")
        return cls(A, S, M, E, r["step_ms"] * 1e3, float(np.median(S - A)),
                   f"profile batch={r['batch']} ctx={r['context']}")

    def tap_time(self, tap: str, target: int) -> float | None:
        """Time at which tap 'dX' of target layer is available, or None if the layer is too shallow."""
        j = target - int(tap[0])
        if j < 0:
            return None
        return (self.A if tap[1] == "A" else self.M)[j]


@dataclass
class Trace:
    own_rank: np.ndarray  # [S, L, k]
    pred: np.ndarray  # [S, L, T, k']
    taps: list
    own: list  # [S][L] -> frozenset
    model: str = ""
    name: str = ""
    head_rank: dict | None = None  # issue tap -> [S, L, n] trained-head ranking, -1 = none (see sim.heads)

    @classmethod
    def load(cls, path: str) -> "Trace":
        z = np.load(path)
        meta = json.loads(str(z["meta"]))
        own = z["own"][:, :, 0].astype(np.int64)
        pred = z["pred"][:, :, :, 0].astype(np.int64)
        sets = [[frozenset(x for x in row.tolist() if x >= 0) for row in step] for step in own]
        return cls(own, pred, meta["taps"], sets, str(meta.get("model", "")), os.path.basename(path))


# ----------------------------------------------------------------------------- sources
@dataclass(frozen=True)
class Source:
    kind: str  # "tap": training-free lookahead prediction; "head": trained re-ranking of the taps;
    #            "prev": previous step's selection; "oracle"
    tap: str  # "2M" issues after attention two layers earlier; a head issues at its latest tap
    mult: float = 1.0  # prefetch budget k' = mult * k (taps and heads)

    @property
    def label(self) -> str:
        return f"{self.kind}:{self.tap}" + (f"x{self.mult:g}" if self.kind in ("tap", "head") else "")


def source_blocks(src: Source, tr: Trace, s: int, layer: int, k: int, tapidx: dict) -> np.ndarray:
    if src.kind == "tap":
        b = tr.pred[s, layer, tapidx[src.tap], : int(round(src.mult * k))]
        return b[b >= 0]
    if src.kind == "head":
        if not tr.head_rank or src.tap not in tr.head_rank:
            raise ValueError(f"head source {src.tap} needs traces with that head_rank, see pocketkv.sim.heads")
        b = tr.head_rank[src.tap][s, layer, : int(round(src.mult * k))]
        return b[b >= 0]
    if src.kind == "prev":
        b = tr.own_rank[s - 1, layer]
    else:
        b = tr.own_rank[s, layer]
    return b[b >= 0]


# ----------------------------------------------------------------------------- simulator
def simulate(traces: list[Trace], tl: Timeline, ssd: SSDModel, quota_tokens: int, policy,
             block_size: int = 16, block_bytes: int = 16384, ssd_after: SSDModel | None = None) -> dict:
    """Run one decode batch (one request per trace). Returns mean per-step metrics.

    ssd_after: if given, the device switches to this model halfway through the run
    (e.g. a laptop SSD heating up and throttling); policies are not told.
    """
    if not traces or any(len(tr.own) < 2 for tr in traces):
        raise ValueError("replay needs at least one trace with two or more steps")
    B, L = len(traces), len(tl.A)
    if any(tr.own_rank.shape[1:] != (L, traces[0].own_rank.shape[-1]) or tr.taps != traces[0].taps
           for tr in traces):
        raise ValueError("traces and timeline need matching layer counts, top-k and taps")
    S = min(t.own_rank.shape[0] for t in traces)
    k = traces[0].own_rank.shape[-1]
    tapidx = {name: i for i, name in enumerate(traces[0].taps)}
    cap = max(1, quota_tokens // block_size) * L * B
    cache: OrderedDict = OrderedDict()  # (request, layer, block) -> arrival cell [time_us]
    dev = Device(ssd)

    def insert(key, arrival):
        cache[key] = arrival
        cache.move_to_end(key)
        while len(cache) > cap:
            cache.popitem(last=False)

    # Warm-up stand-in for MFlashKV's prefill-tail warm-up: step 0's own selections.
    for r, tr in enumerate(traces):
        for layer in range(L):
            for b in tr.own[0][layer]:
                insert((r, layer, b), [0.0])

    policy.start(traces=traces, timeline=tl, k=k, tapidx=tapidx, device=dev, n_layers=L)
    now, steps = 0.0, []
    for s in range(1, S):
        if ssd_after is not None and s == S // 2:
            dev.m = ssd_after
        start, delay = now, 0.0
        srcs, sched = [None] * L, defaultdict(list)
        for layer in range(L):
            src = policy.source(s, layer)
            if src is None:
                continue
            if src.kind in ("tap", "head") and tl.tap_time(src.tap, layer) is None:
                continue  # no source layer that far back: on-demand
            j = max(0, layer - int(src.tap[0]))
            srcs[layer] = src
            sched[(j, src.tap[1])].append(layer)
        fetched = [[set() for _ in range(B)] for _ in range(L)]
        m = dict(reads=0, corrective=0, promoted=0, wasted=0, stalled_layers=0)

        def issue(layer: int, t: float) -> None:
            keys = []
            for r, tr in enumerate(traces):
                for b in source_blocks(srcs[layer], tr, s, layer, k, tapidx).tolist():
                    key = (r, layer, b)
                    if key not in cache:  # resident or already in flight
                        keys.append(key)
                        fetched[layer][r].add(b)
            cell = dev.submit(t, len(keys), hi=False)
            for key in keys:
                insert(key, cell)
            m["reads"] += len(keys)

        for j in range(L):
            for layer in sched.get((j, "A"), ()):
                issue(layer, start + tl.A[j] + delay + tl.sel_us)
            t_att = start + tl.S[j] + delay
            missing, late, needed, prior = [], [], [], []
            for r, tr in enumerate(traces):
                need = tr.own[s][j]
                prior.append({b for b in need if (r, j, b) in cache and b not in fetched[j][r]})
                for b in need:
                    key = (r, j, b)
                    needed.append(key)
                    arr = cache.get(key)
                    if arr is None:
                        missing.append(key)
                    else:
                        if arr[0] > t_att:
                            late.append(key)  # prefetch still in flight
                        cache.move_to_end(key)
                m["wasted"] += len(fetched[j][r] - need)
            if missing or late:
                # misses plus late prefetches go out as one high-priority batch; promoted
                # blocks are charged device time again (conservative against prefetching)
                cell = dev.submit(t_att, len(missing) + len(late), hi=True)
                fin = cell[0]
                for key in missing:
                    insert(key, cell)
                for key in late:
                    if key in cache and cache[key][0] > fin:
                        cache[key] = cell  # detach from the lo batch; keeps LRU position
                m["reads"] += len(missing)
                m["corrective"] += len(missing)
                m["promoted"] += len(late)
            ready = max([t_att] + [cache[key][0] for key in needed if key in cache])
            stall = ready - t_att
            m["stalled_layers"] += stall > 0
            delay += stall
            policy.feedback(s, j, prior, cache, fetched)
            for layer in sched.get((j, "M"), ()):
                issue(layer, start + tl.M[j] + delay + tl.sel_us)
        now = start + tl.end + delay
        steps.append(dict(stall_us=delay, step_us=tl.end + delay, **m))

    out = {key: float(np.mean([st[key] for st in steps])) for key in steps[0]}
    out["stall_p90_us"] = float(np.percentile([st["stall_us"] for st in steps], 90))
    out["tokens_per_s"] = B / (out["step_us"] * 1e-6)
    out["read_mb_per_step"] = out["reads"] * block_bytes / 1e6  # one read = one block of one layer
    return out

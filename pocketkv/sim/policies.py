"""Trace replay policies. The live engine uses store.adaptive.AdaptivePrefetch.

Static      one Source for every layer: on-demand (None), Janus-style fixed tap and
            budget, SolidAttention-style previous-step reuse, or the oracle.
Adaptive    per layer, picks the option with the lowest expected critical-path time,
            from quantities a real engine can observe online:
              * per option, how many blocks it would read, how many of those the
                layer then needs, and how many corrective reads it would leave
                (counterfactual, from the exact selection that always runs),
              * SSD batch latency and the queueing delay its prefetches see, both
                measured from the engine's own completed reads,
              * SSD utilization (device time used per step / step time),
              * each layer's compute window (the decode timeline).
"""
from __future__ import annotations

import numpy as np

from pocketkv import TAPS
from pocketkv.sim.simulator import Source, source_blocks

MULTS = (1.0, 1.5, 2.0)


class Static:
    def __init__(self, src: Source | None):
        self.src = src
        self.name = "on-demand" if src is None else src.label

    def start(self, **_):
        pass

    def source(self, s: int, layer: int):
        return self.src

    def feedback(self, *_):
        pass


def static_options() -> list[Source]:
    return [Source("tap", t, m) for t in TAPS for m in MULTS]


def adaptive_options() -> list[Source | None]:
    return [None] + [Source("tap", t, m) for t, m in
                     (("1A", 1.0), ("1A", 1.5), ("1A", 2.0), ("1M", 1.0), ("1M", 1.5),
                                    ("1M", 2.0), ("2A", 1.0), ("2M", 1.0), ("2M", 1.5))]


class Adaptive:
    """Per-layer choice among a few options by EWMA of a counterfactual critical-path cost.

    For a layer's option o with n_read blocks it would fetch, n_hit of them needed,
    n_corr needed blocks it would leave missing, and window w:
        arrive = a + n_read * b + backlog          (low-priority queue)
        crit   = lat(n_corr)            if arrive <= w
               = lat(n_corr + n_hit)    otherwise (late prefetches get promoted)
        cost   = crit + rho / (1 - rho) * b * (n_read - n_hit)
    The last term charges useless reads by how congested the device is (M/M/1-like).
    """

    def __init__(self, options=None, alpha: float = 0.3, name: str = "adaptive"):
        self.options = list(options) if options is not None else adaptive_options()
        if None not in self.options:
            self.options = [None] + self.options
        self.alpha, self.name = alpha, name

    def start(self, traces, timeline, k, tapidx, device, n_layers):
        self.traces, self.tl, self.k, self.tapidx, self.dev = traces, timeline, k, tapidx, device
        m = device.m
        self.sync, self.a, self.b = m.sync_us, m.a_us, m.b_us + m.h2d_us  # priors, refit online
        self.backlog, self.rho, self.seen, self.t_obs = 0.0, 0.0, 0, 0.0
        self.cost = np.full((n_layers, len(self.options)), np.nan)
        self.window = np.full((n_layers, len(self.options)), -np.inf)
        for layer in range(n_layers):
            for i, o in enumerate(self.options):
                if o is None:
                    self.window[layer, i] = 0.0
                    continue
                if o.kind in ("tap", "head"):  # a head issues at its latest tap, like that tap
                    t = timeline.tap_time(o.tap, layer)
                else:
                    t = timeline.A[max(0, layer - int(o.tap[0]))]
                if t is not None:
                    self.window[layer, i] = timeline.S[layer] - t - timeline.sel_us

    def _lat(self, n: float) -> float:
        return 0.0 if n <= 0 else self.sync + self.a + n * self.b

    def _observe_device(self) -> None:
        """Refit latency from urgent batches; track prefetch queueing and utilization."""
        log = self.dev.log
        new, self.seen = log[self.seen:], len(log)
        if not new:
            return
        hi = [(n, lat) for n, lat, h in log[-512:] if h]
        if len(hi) >= 8:
            n, lat = np.asarray(hi, float).T
            if np.ptp(n) > 0:
                b, a = np.polyfit(n, lat, 1)
                self.b, self.a = max(b, 0.05), max(a - self.sync, 1.0)
        lo_delay = [lat - self._lat(n) for n, lat, h in new if not h]
        if lo_delay:
            self.backlog = 0.7 * self.backlog + 0.3 * max(0.0, float(np.mean(lo_delay)))
        # utilization over real elapsed time (stalled steps last longer than the GPU profile)
        elapsed, self.t_obs = self.dev.now - self.t_obs, self.dev.now
        work = sum(n for n, _, _ in new) * self.b
        self.rho = 0.7 * self.rho + 0.3 * min(0.95, work / max(elapsed, self.tl.end, 1.0))

    def source(self, s: int, layer: int):
        if layer == 0:
            self._observe_device()  # once per step, before the step's choices
        row = np.where(np.isfinite(self.window[layer]), self.cost[layer], np.nan)
        if np.all(np.isnan(row)):
            return None
        return self.options[int(np.nanargmin(row))]

    def feedback(self, s, j, prior, cache, fetched):
        """Score every option for layer j from what this step revealed."""
        tax = self.rho / (1.0 - self.rho) * self.b
        need = [tr.own[s][j] for tr in self.traces]
        for i, o in enumerate(self.options):
            w = self.window[j, i]
            if not np.isfinite(w):
                continue
            n_read = n_hit = n_corr = 0
            for r, tr in enumerate(self.traces):
                missing = need[r] - prior[r]
                if o is None:
                    n_corr += len(missing)
                    continue
                pset = set(source_blocks(o, tr, s, j, self.k, self.tapidx).tolist())
                n_read += sum(1 for b in pset if not ((r, j, b) in cache and b not in fetched[j][r]))
                hits = len(missing & pset)
                n_hit += hits
                n_corr += len(missing) - hits
            arrive = self.a + n_read * self.b + self.backlog if n_read else 0.0
            crit = self._lat(n_corr) if arrive <= w else self._lat(n_corr + n_hit)
            c = crit + tax * (n_read - n_hit)
            old = self.cost[j, i]
            self.cost[j, i] = c if np.isnan(old) else (1 - self.alpha) * old + self.alpha * c

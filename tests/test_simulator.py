"""Simulator checks on synthetic traces with hand-computable answers."""
import numpy as np
import pytest

from pocketkv.sim.policies import TAPS, Adaptive, Static
from pocketkv.sim.simulator import Device, SSDModel, Source, Timeline, Trace, simulate

L, K, STEPS = 6, 4, 5


def _trace(pred_equals_own: bool) -> Trace:
    # every step selects fresh blocks, so nothing is ever a cache hit without prefetch
    own = np.array([[[s * 100 + layer * 10 + i for i in range(K)] for layer in range(L)] for s in range(STEPS)])
    other = own + 50_000
    src = own if pred_equals_own else other
    pred = np.repeat(np.pad(src, ((0, 0), (0, 0), (0, K)), constant_values=-1)[:, :, None], len(TAPS), axis=2)
    sets = [[frozenset(row.tolist()) for row in step] for step in own]
    return Trace(own, pred, list(TAPS), sets)


def _timeline(layer_us=1000.0) -> Timeline:
    A = np.arange(L) * layer_us
    return Timeline(A, A + 100, A + 500, A + layer_us, L * layer_us, 50.0)


SSD = SSDModel(a_us=80.0, b_us=10.0, sync_us=30.0, h2d_us=0.0)


def test_zero_latency_ssd_never_stalls():
    free = SSDModel(0.0, 0.0, 0.0, 0.0)
    for pol in (Static(None), Static(Source("tap", "2M")), Adaptive()):
        assert simulate([_trace(False)], _timeline(), free, 4096, pol)["stall_us"] == 0.0


def test_on_demand_stall_is_one_batch_per_layer():
    r = simulate([_trace(True)], _timeline(), SSD, 4096, Static(None))
    assert r["stall_us"] == pytest.approx(L * SSD.latency(K))
    assert r["corrective"] == L * K


def test_perfect_prediction_with_big_window_hides_everything():
    r = simulate([_trace(True)], _timeline(), SSD, 4096, Static(Source("tap", "2M")))
    # layers 0-1 have no source two layers back and stay on demand
    assert r["stall_us"] == pytest.approx(2 * SSD.latency(K))
    assert r["corrective"] == 2 * K


def test_wrong_prediction_reads_twice_and_does_not_help():
    good = simulate([_trace(True)], _timeline(), SSD, 4096, Static(None))
    bad = simulate([_trace(False)], _timeline(), SSD, 4096, Static(Source("tap", "2M")))
    assert bad["stall_us"] >= good["stall_us"] - 1e-6
    assert bad["reads"] > good["reads"]


def test_adaptive_learns_to_prefetch_when_predictions_are_right():
    ad = simulate([_trace(True)], _timeline(), SSD, 4096, Adaptive())
    od = simulate([_trace(True)], _timeline(), SSD, 4096, Static(None))
    assert ad["stall_us"] < 0.5 * od["stall_us"]


def test_corrective_reads_jump_the_prefetch_queue():
    dev = Device(SSD)
    lo = dev.submit(0.0, 100, hi=False)
    fin_lo = lo[0]
    fin_hi = dev.submit(10.0, 2, hi=True)[0]
    assert fin_hi == pytest.approx(10.0 + SSD.latency(2))  # does not wait for the 100 prefetches
    assert lo[0] == pytest.approx(fin_lo + 2 * SSD.b_us)  # prefetch pushed back
    assert dev.submit(20.0, 1, hi=False)[0] > fin_lo  # new prefetches queue behind everything


def test_adaptive_stops_prefetching_useless_predictions():
    ad = simulate([_trace(False)], _timeline(), SSD, 4096, Adaptive(options=[Source("tap", "2M")]))
    od = simulate([_trace(False)], _timeline(), SSD, 4096, Static(None))
    assert ad["reads"] < 1.5 * od["reads"]  # after the first step it chooses "no prefetch"

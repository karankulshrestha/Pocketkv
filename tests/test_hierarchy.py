import json
from random import Random

import numpy as np
import pytest

from pocketkv.cli import main
from pocketkv.sim.hierarchy import ARC, demo, replay
from pocketkv.sim.simulator import SSDModel


def test_three_tier_path_and_transfer_cost():
    own = np.array([1, 1, 2, 1, 3, 2]).reshape(-1, 1, 1, 1)
    row = replay(own, 1, 2, ssd=SSDModel(10, 2, sync_us=3, h2d_us=1))
    assert (row["gpu_hits"], row["ram_hits"], row["ssd_reads"]) == (1, 1, 4)
    assert row["estimated_stall_us_per_step"] == round((4 * 16 + 1) / 6, 2)
    assert row["ssd_read_bytes"] == 4 * 16384
    assert row["gpu_evictions"] == 4 and row["ram_evictions"] == 2


@pytest.mark.parametrize("policy", ["lru", "arc"])
def test_requests_layers_padding_and_batch_hits(policy):
    own = np.array([[[[2, 2, -1], [2, -1, -1]], [[2, -1, -1], [-1, -1, -1]]]])
    row = replay(np.repeat(own, 2, axis=0), 0, 3, policy)
    assert (row["demands"], row["ram_hits"], row["ssd_reads"]) == (6, 3, 3)
    own = np.array([[[[5, -1]]], [[[0, 5]]]])
    assert replay(own, 1, 0, policy)["gpu_hits"] == 1
    assert replay(own, 0, 1, policy)["ram_hits"] == 1


def test_arc_resident_and_ghost_budgets():
    rng = Random(123)
    cache = ARC(4)
    targets = set()
    for _ in range(400):
        key = rng.randrange(9)
        if not cache.hit(key):
            cache.admit(key)
        lists = [cache.recent, cache.frequent, cache.recent_ghost, cache.frequent_ghost]
        assert len(cache.recent) + len(cache.frequent) <= 4
        assert len(cache.recent) + len(cache.recent_ghost) <= 4
        total = sum(map(len, lists))
        assert total == len(set().union(*lists)) <= 8
        targets.add(cache.target)
    assert min(targets) == 0 and max(targets) == 4


def test_cli_compares_same_recording(tmp_path, capsys):
    trace = tmp_path / "tiny.npz"
    np.savez(trace, own=np.array([0, 1, 0, 1]).reshape(-1, 1, 1, 1))
    main(["simulate", "--trace", str(trace), "--gpu-blocks", "1", "--ram-blocks", "2"])
    rows = json.loads(capsys.readouterr().out)["results"]
    assert [row["ssd_reads"] for row in rows] == [4, 2, 2]
    with pytest.raises(SystemExit):
        main(["simulate", "--gpu-blocks", "-1"])


def test_cli_fits_existing_ssd_profile(tmp_path, capsys):
    profile = tmp_path / "ssd.json"
    profile.write_text(json.dumps({"rows": [
        {"block_kib": 16, "batch": 1, "p50_us": 12},
        {"block_kib": 16, "batch": 4, "p50_us": 18},
    ]}))
    main(["simulate", "--ssd-profile", str(profile), "--policy", "arc"])
    report = json.loads(capsys.readouterr().out)
    assert report["ssd"]["b_us"] == pytest.approx(2)
    row, = report["results"]
    assert row["demands"] == row["gpu_hits"] + row["ram_hits"] + row["ssd_reads"]
    assert row["ssd_reads"] < replay(demo(), 3, 6, "lru")["ssd_reads"]
    with pytest.raises(SystemExit):
        main(["simulate", "--ssd-profile", str(profile), "--block-bytes", "8192"])

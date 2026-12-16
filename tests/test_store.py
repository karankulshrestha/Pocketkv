"""Direct-I/O checks with CPU tensors. Set POCKETKV_TEST_URING=1 to test C++ too."""
import os

import pytest
import torch

from pocketkv.store.ssd_kv import BlockCache, SSDStore

pytestmark = pytest.mark.skipif(os.name != "nt" and not hasattr(os, "O_DIRECT"), reason="requires direct I/O")


@pytest.fixture
def tier(tmp_path, backend):
    st = SSDStore(str(tmp_path / "kv.bin"), 2, 2, 12, 1, 16, 64, torch.float16)
    k = torch.arange(2 * 12, dtype=st.dtype).reshape(2, 1, 12, 1)
    k = k.repeat_interleave(16, 2).expand(-1, -1, -1, 64)
    for layer in range(st.L):
        st.write_blocks(layer, k + layer * 100, -k - layer * 100, 0, st.NB)
    cache = BlockCache(st, 8, "cpu", backend=backend, prefetch_limit=1)
    try:
        yield st, cache
    finally:
        try:
            cache.close()
        finally:
            st.close()


def test_prefetch_budget_and_non_pollution(tier):
    _, cache = tier
    rows = [[0, 1], [1, 2]]
    for layer in (0, 1):
        cache.acquire(layer, rows)
    before = dict(cache.map)
    cache.prefetch(1, [[0, 3, 4], [1, 5, 6]])
    assert cache.stats["prefetch_reads"] == 2
    assert dict(cache.map) == before
    slots = cache.acquire(1, [[3, 1], [7, 2]])
    keys = cache.pool[slots][:, :, 0, 0, 0, 0]
    assert keys.tolist() == [[103, 101], [119, 114]]
    assert cache.stats["prefetch_hits"] == cache.stats["evicted_unused"] == 1
    assert cache.stats["corrective"] == 9
    assert cache.stats["hits"] == 2


def test_reset_drains_unconsumed_reads_and_handles_empty_selection(tier):
    st, cache = tier
    cache.prefetch(0, [[0, 1], [2, 3]])
    cache.reset()
    assert not cache.pending and not cache.groups and not cache.map
    assert cache.acquire(0, [[], []]).shape == (2, 0)
    k = torch.full((2, 1, 16, 64), 33, dtype=st.dtype)
    st.write_blocks(0, k, -k, 2, 3, src_token=0)
    cache.prefetch(0, [[2], [2]])
    data = cache.pool[cache.acquire(0, [[2], [2]])]
    assert (data[:, :, 0] == 33).all() and (data[:, :, 1] == -33).all()


def test_short_read_is_an_error(tier):
    st, cache = tier
    st.resize(st.rec)
    with pytest.raises((OSError, RuntimeError)):
        cache.acquire(0, [[0, 1], [0, 1]])
    with pytest.raises(RuntimeError, match="Reset"):
        cache.acquire(0, [[0, 1], [0, 1]])
    cache.reset()
    st.resize(st.L * st.B * st.NB * st.rec)
    k = torch.full((2, 1, 16, 64), 123, dtype=st.dtype)
    st.write_blocks(0, k, -k, 1, 2, src_token=0)
    slots = cache.acquire(0, [[1], [1]])
    assert (cache.pool[slots][:, :, 0] == 123).all()


def test_existing_file_is_protected(tmp_path):
    path = tmp_path / "existing.bin"
    path.write_bytes(b"keep")
    args = (str(path), 1, 1, 1, 1, 16, 64, torch.float16)
    with pytest.raises(FileExistsError):
        SSDStore(*args)
    assert path.read_bytes() == b"keep"
    store = SSDStore(*args, overwrite=True)
    store.close()
    assert path.stat().st_size == 4096


def test_out_of_order_runs_and_repeated_eviction(tier):
    _, cache = tier
    for i in range(24):
        a = i % 9
        rows = [[a + 1, a], [a, a + 2]]
        cache.prefetch(i % 2, rows)
        slots = cache.acquire(i % 2, rows)
        actual = cache.pool[slots][:, :, 0, 0, 0, 0]
        expected = torch.tensor(rows) + torch.tensor([[0], [12]]) + i % 2 * 100
        assert torch.equal(actual, expected)
        assert len(cache.map) <= cache.P


def test_native_queue_backpressure_and_multiple_inflight_layers(tmp_path, native_backend):
    # A strided selection forces more independent reads than the 256-entry ring.
    st = SSDStore(str(tmp_path / "large.bin"), 2, 1, 600, 1, 16, 64, torch.float16)
    cache = BlockCache(st, 600, "cpu", backend=native_backend, prefetch_limit=300)
    try:
        k = torch.arange(600, dtype=st.dtype).reshape(1, 1, 600, 1)
        k = k.repeat_interleave(16, 2).expand(-1, -1, -1, 64)
        rows = [list(range(0, 600, 2))]
        for layer in (0, 1):
            st.write_blocks(layer, k + layer, -k, 0, 600)
            cache.prefetch(layer, rows)
        for layer in (1, 0):
            slots = cache.acquire(layer, rows)
            assert torch.equal(cache.pool[slots][:, :, 0, 0, 0, 0], torch.tensor(rows) + layer)
        assert cache.stats["prefetch_hits"] == 600
    finally:
        cache.close()
        st.close()

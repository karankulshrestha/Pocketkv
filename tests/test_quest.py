"""CPU tests for the block index and selection helpers."""
import pytest
import torch

from pocketkv import DEFAULT_MODEL
from pocketkv.index.quest import BlockIndex, SparseConfig, block_scores, rank_blocks, select_blocks, token_indices


def _index(k_cache, bs):
    B, H, T, D = k_cache.shape
    ix = BlockIndex(B, H, T // bs + 1, D, bs, "cpu", k_cache.dtype)
    ix.update(k_cache, T)
    return ix


def test_scores_upper_bound_true_max_dot():
    torch.manual_seed(0)
    B, Hq, Hkv, T, D, bs = 2, 6, 2, 160, 32, 16
    k = torch.randn(B, Hkv, T, D)
    q = torch.randn(B, Hq, D)
    ix = _index(k, bs)
    s = block_scores(q, ix, T // bs)
    rep = Hq // Hkv
    dots = torch.einsum("bgrd,bgtd->bgrt", q.view(B, Hkv, rep, D), k)  # per head, per token
    true = dots.view(B, Hq, T // bs, bs).amax(-1).amax(1)  # [B, nb]
    assert torch.all(s >= true - 1e-4)


def test_incremental_update_matches_full():
    torch.manual_seed(1)
    k = torch.randn(1, 2, 100, 8)
    full = _index(k, 16)
    inc = BlockIndex(1, 2, 8, 8, 16, "cpu", k.dtype)
    for n in range(1, 101):
        inc.update(k, n)
    assert inc.n_blocks == full.n_blocks == 6
    assert torch.equal(inc.kmin[:, :, :6], full.kmin[:, :, :6])
    assert torch.equal(inc.kmax[:, :, :6], full.kmax[:, :, :6])


def test_rank_blocks_sorted_and_in_range():
    scores = torch.tensor([[5.0, 1.0, 9.0, 3.0, 7.0, 2.0]])
    sel = rank_blocks(scores, 1, 5, 3)
    assert sel.tolist() == [[2, 4, 3]]
    assert rank_blocks(scores, 3, 3, 4).shape == (1, 0)


def test_token_indices_cover_everything_when_all_selected():
    cfg = SparseConfig(block_size=16, top_k=1000, n_sink=2, n_local=2)
    for n in (1, 20, 64, 65, 130, 517):
        lo, hi = cfg.candidate_range(n)
        sel = torch.arange(lo, hi).flip(0)[None]  # any order
        idx = token_indices(sel, n, cfg)
        assert idx[0].tolist() == list(range(n)), n


def test_token_indices_sparse_has_no_duplicates():
    cfg = SparseConfig(block_size=16, top_k=3, n_sink=1, n_local=1)
    n = 16 * 10 + 5
    sel = torch.tensor([[7, 2, 4]])
    idx = token_indices(sel, n, cfg)[0].tolist()
    assert len(idx) == len(set(idx)) == 16 + 3 * 16 + (16 + 5)
    assert idx == sorted(idx)


def test_adaptive_budget_tracks_query_and_ignores_pinned_pages():
    cfg = SparseConfig(block_size=1, top_k=8, min_blocks=2, coverage=0.75)
    keys = torch.tensor([100., 4., 4., 3., 3., 0., 0., 0., 0., 100.]).view(1, 1, 10, 1)
    index = _index(keys, 1)
    for query, width in [(4., 2), (1., 4), (0., 8)]:
        sel = select_blocks(torch.full((1, 1, 1), query), index, 1, 9, cfg)
        assert sorted(sel[0].tolist()) == list(range(1, width + 1))
    q = torch.ones(1, 1, 1)
    assert select_blocks(q, index, 1, 1, cfg).shape == (1, 0)
    assert select_blocks(q, index, 1, 2, cfg).tolist() == [[1]]


def test_adaptive_caps_and_shared_batch_width():
    cfg = SparseConfig(block_size=1, top_k=5, min_blocks=2, coverage=0.8)
    keys = torch.arange(12.).expand(2, 1, 12).unsqueeze(-1)
    index = _index(keys, 1)
    q = torch.tensor([[[10.], [-5.]], [[0.], [0.]]])
    sel = select_blocks(q, index, 1, 11, cfg)
    assert sel.shape == (2, 5)
    assert set(sel[0, :2].tolist()) == {1, 10}
    assert select_blocks(q, index, 1, 4, cfg).shape == (2, 3)


def test_budget_defaults_and_quota_validation():
    assert SparseConfig.for_model(DEFAULT_MODEL, 2048) == SparseConfig()
    assert SparseConfig.for_model(DEFAULT_MODEL, 4096, adaptive_blocks=True).top_k == 256
    assert SparseConfig.for_model("other", 8192, adaptive_blocks=True).min_blocks == 256
    for options in (dict(adaptive_blocks=True), dict(top_k=256), dict(coverage=0.9)):
        with pytest.raises(ValueError):
            SparseConfig.for_model(DEFAULT_MODEL, 2048, **options)
    with pytest.raises(ValueError):
        SparseConfig.for_model(DEFAULT_MODEL, 8192, adaptive_blocks=True, coverage=float("nan"))

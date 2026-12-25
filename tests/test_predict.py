"""CPU checks for the trained per-layer predictors, on synthetic traces."""
import numpy as np
import pytest

from pocketkv.predict.model import (BlockHead, HeadConfig, Sample, build_samples, candidate_order,
                                    candidate_stats, features_for, load_predictors, rank_taps,
                                    recall_at, save_predictors, uncached)
from pocketkv.predict.train import evaluate, load_traces, rank_loss, split, train_layer


def synthetic_trace(n_steps=6, n_layers=4, k=8, k_pred=16, n_taps=8, seed=0):
    """A trace where tap predictions correlate with the true read set but are noisy.

    Shapes match pocketkv.trace.record: own [S, L, k], pred [S, L, T, k'].
    """
    rng = np.random.default_rng(seed)
    n_blocks = 64
    own = np.full((n_steps, n_layers, k), -1, dtype=np.int64)
    pred = np.full((n_steps, n_layers, n_taps, k_pred), -1, dtype=np.int64)
    for s in range(n_steps):
        for layer in range(n_layers):
            truth = rng.choice(n_blocks, size=k, replace=False)
            own[s, layer] = truth
            for tap in range(n_taps):
                # each tap sees a noisy view: mostly true blocks, some noise
                seen = set(truth[: k - 2].tolist())
                seen.update(rng.choice(n_blocks, size=2, replace=False).tolist())
                seen = list(seen) + list(rng.choice(n_blocks, size=k_pred - len(seen), replace=False))
                pred[s, layer, tap] = rng.permutation(seen[:k_pred])
    taps = [f"{d}{t}" for d in (1, 2, 3, 4) for t in ("A", "M")]
    return dict(own=own, pred=pred, taps=taps[:n_taps])


def test_candidate_order_prefers_agreement():
    pred = np.full((2, 4), -1, dtype=np.int64)
    pred[0] = [5, 6, 7, 8]
    pred[1] = [6, 7, 9, 5]
    order = candidate_order(pred)
    # 5 and 6 each have 2 votes; 5 wins the tie on best rank (0 vs 1)
    assert order[0] == 5
    assert order[1] == 6
    assert set(order) == {5, 6, 7, 8, 9}


def test_rank_taps_marks_presence():
    pred = np.array([[3, -1], [-1, 4]])
    rank, present = rank_taps(pred)
    assert present.tolist() == [[1.0, 0.0], [0.0, 1.0]]
    assert rank[0][0] == 0.0 and rank[1][1] == 1.0
    assert rank[0][1] == 0.0  # absent slots carry no rank


def test_features_align_with_order():
    pred = np.array([[10, 11, -1], [11, 12, -1]])
    order = candidate_order(pred)
    feats = features_for(pred, order)
    # 2 taps -> 2*2 per-tap columns plus 3 aggregate columns
    assert feats.shape == (len(order), 2 * 2 + 3)
    row = order.index(11)
    assert feats[row, 1] == 1.0 and feats[row, 3] == 1.0  # present in both taps
    # aggregate columns: votes/T, mean reciprocal rank, normalized best rank
    assert feats[row, 4] == 1.0  # 11 seen by both of 2 taps
    assert feats[row, 5] > 0.0
    assert feats[row, 6] > 0.0


def test_candidate_stats_counts_votes_and_ranks():
    pred = np.array([[10, 11], [11, 12]])
    stats = candidate_stats(pred)
    assert stats[11][0] == 2  # seen by both taps
    assert stats[10][0] == 1 and stats[12][0] == 1
    # 11 is ranked first by both taps -> best rank 0; 10 ranked first by tap 0
    assert stats[11][2] == 0 and stats[10][2] == 0


def test_build_samples_shapes_and_labels():
    trace = synthetic_trace()
    samples = build_samples([trace], layer=0, budget=32)
    assert samples and all(isinstance(s, Sample) for s in samples)
    s = samples[0]
    assert s.feats.shape[0] == len(s.ids) == len(s.member)
    assert s.n_features == s.feats.shape[1]
    assert set(np.unique(s.member)) <= {0.0, 1.0}
    assert (s.member > 0.5).sum() <= 8  # never more members than the true top-k
    assert len(s.target) >= 1


def test_train_improves_recall_over_union():
    trace = synthetic_trace(n_steps=40, seed=1)
    samples = build_samples([trace], layer=0, budget=24)
    head = train_layer(samples, HeadConfig(hidden=32), epochs=40, lr=1e-2, batch=8, seed=0)
    result = evaluate(head, samples, 8)
    assert result["recall"] > result["union_recall"]  # the head beats the agreement order


def test_rank_loss_is_zero_when_single_class():
    import torch

    scores = torch.tensor([1.0, 2.0, 3.0])
    assert float(rank_loss(scores, torch.tensor([1.0, 1.0, 1.0]))) == 0.0
    assert float(rank_loss(scores, torch.tensor([0.0, 0.0, 0.0]))) == 0.0


def test_rank_loss_penalizes_inverted_order():
    import torch

    # member[1]=1.0: index 1 is the member, index 0 the non-member
    member = torch.tensor([0.0, 1.0])
    inverted = torch.tensor([5.0, -5.0])  # non-member ranked far above the member
    assert float(rank_loss(inverted, member)) > 0.0
    correct = torch.tensor([-5.0, 5.0])  # member ranked far above the non-member
    assert float(rank_loss(correct, member)) == 0.0


def test_save_and_load_roundtrip(tmp_path):
    trace = synthetic_trace(n_steps=4)
    samples = build_samples([trace], layer=0, budget=24)
    head = train_layer(samples, HeadConfig(hidden=16), epochs=3, lr=1e-2, batch=4, seed=0)
    path = str(tmp_path / "heads.json")
    save_predictors({0: head}, path, dict(taps=["1A"], top_k=8))
    heads, meta = load_predictors(path)
    assert 0 in heads and meta["top_k"] == 8
    s = samples[0]
    restored = heads[0].predict_topk(s.feats, s.ids, 8)
    assert restored.tolist() == head.predict_topk(s.feats, s.ids, 8).tolist()


def test_uncached_filters_cached_blocks():
    predicted = np.array([5, 9, 3, 11])
    assert uncached(predicted, {9, 3}, k=4).tolist() == [5, 11]
    assert uncached(predicted, {5, 9, 3, 11}, k=4).tolist() == []
    assert uncached(predicted, set(), k=2).tolist() == [5, 9]  # prediction order is kept


def test_split_holdout():
    traces = [synthetic_trace(seed=i) for i in range(10)]
    train, eval_ = split(traces, 0.3, seed=0)
    assert len(train) + len(eval_) == 10 and len(eval_) == 3
    assert split(traces, 0.0, seed=0)[1] == []


def test_load_traces_rejects_batch(tmp_path):
    own = np.zeros((2, 3, 2, 4), dtype=np.int64)  # batch dimension 2
    np.savez_compressed(tmp_path / "bad.npz", own=own, pred=np.zeros((2, 3, 8, 2, 6), np.int64),
                        meta=np.array('{"taps": ["1A"]}'))
    with pytest.raises(ValueError, match="batch"):
        load_traces([str(tmp_path / "bad.npz")])


def test_load_traces_reads_recorded_shape(tmp_path):
    own = np.zeros((3, 2, 1, 4), dtype=np.int32)
    pred = np.zeros((3, 2, 8, 1, 6), dtype=np.int32)
    np.savez_compressed(tmp_path / "good.npz", own=own, pred=pred,
                        meta=np.array('{"taps": ["1A", "1M"]}'))
    traces = load_traces([str(tmp_path / "good.npz")])
    assert traces[0]["own"].shape == (3, 2, 4)
    assert traces[0]["pred"].shape == (3, 2, 8, 6)
"""One small MLP per layer that re-ranks lookahead taps into the layer's true read set.

MFlashKV (arXiv 2612.09588, Sec. 5.1) removes prediction error by training the model
itself: layer l's indexer reads layer l-2's pre-MoE state and its Top-k output is the
final read set. This is the offline equivalent for a checkpoint we cannot retrain:
for every layer, the recorded taps (1A..4M, the same hidden states MFlashKV taps)
become candidate blocks with rank features, a per-layer head re-ranks them, and the
head is trained against the layer's own top-k, the block set attention actually
consumes.

The head sees only block ids and tap features, never KV values, so its cost stays
inside the selection window MFlashKV opens.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass

import numpy as np

TAP_NAMES = ("1A", "1M", "2A", "2M", "3A", "3M", "4A", "4M")


@dataclass(frozen=True)
class HeadConfig:
    """Architecture of the per-layer re-ranking head."""

    hidden: int = 64
    depth: int = 1  # hidden layers before the output projection
    dropout: float = 0.0

    def as_dict(self) -> dict:
        return dict(hidden=self.hidden, depth=self.depth, dropout=self.dropout)


@dataclass(frozen=True)
class Sample:
    """One (step, layer) ranking problem.

    feats: [n_cand, F] tap rank/presence plus aggregate features, aligned with ids.
    ids:   [n_cand] candidate block ids, most tap agreement first.
    member:[n_cand] 1.0 when the block is in the layer's own top-k at this step.
    """

    feats: np.ndarray
    ids: np.ndarray
    member: np.ndarray

    @property
    def n_features(self) -> int:
        return self.feats.shape[1]

    @property
    def target(self) -> np.ndarray:
        return self.ids[self.member > 0.5]


def mask_taps(pred: np.ndarray, taps, min_depth: int) -> np.ndarray:
    """Copy of pred [..., T, k'] with taps shallower than min_depth layers back set to -1 (absent).

    A head that only reads taps at least min_depth layers back can issue its prefetch at
    the {min_depth}M point, earlier than a head that also waits for the 1A/1M taps.
    """
    if min_depth <= 1:
        return pred
    out = pred.copy()
    for t, name in enumerate(taps):
        if int(name[0]) < min_depth:
            out[..., t, :] = -1
    return out


def rank_taps(pred_layer: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-tap rank position and presence for one (step, layer).

    pred_layer: [T, k'] ranked tap ids, -1 for absent.
    """
    T, kp = pred_layer.shape
    pos = np.arange(kp, dtype=np.float32) / max(1, kp - 1)
    present = (pred_layer >= 0).astype(np.float32)
    return np.where(pred_layer >= 0, pos[None, :], 0.0).astype(np.float32), present


def candidate_stats(pred_layer: np.ndarray) -> dict[int, tuple[int, float, int]]:
    """Per-candidate aggregate signals the union order does not expose directly.

    Returns {block_id: (votes, mean_reciprocal_rank, best_rank)}. Votes count how
    many taps selected the block; mean reciprocal rank averages 1/(rank+1) over the
    taps that did, weighting strong early placements; best_rank is the top placement.
    """
    T, kp = pred_layer.shape
    votes: dict[int, int] = {}
    rrs: dict[int, list[float]] = {}
    best_rank: dict[int, int] = {}
    for tap_row in pred_layer:
        for rank, bid in enumerate(tap_row):
            if bid < 0:
                continue
            bid = int(bid)
            votes[bid] = votes.get(bid, 0) + 1
            rrs.setdefault(bid, []).append(1.0 / (rank + 1))
            best_rank[bid] = min(best_rank.get(bid, kp), rank)
    return {b: (votes[b], float(np.mean(rrs[b])), best_rank[b]) for b in votes}


def candidate_order(pred_layer: np.ndarray) -> list[int]:
    """Candidate block ids ordered by tap agreement: most taps first, then best rank."""
    stats = candidate_stats(pred_layer)
    return sorted(stats, key=lambda b: (-stats[b][0], stats[b][2]))


def features_for(pred_layer: np.ndarray, order: list[int]) -> np.ndarray:
    """[n_cand, 2*T+3] features aligned with candidate_order.

    Per tap: normalized rank position and presence (2*T columns). Plus three
    aggregate columns the raw union order does not expose: normalized vote count,
    mean reciprocal rank, and normalized best rank. The aggregates let the head learn
    a calibrated combination instead of copying the agreement order.
    """
    T, kp = pred_layer.shape
    # Index taps by block id, not column position: block ids run far past kp.
    by_id: dict[int, list[tuple[int, int]]] = {}
    for t in range(T):
        for col in range(kp):
            bid = int(pred_layer[t][col])
            if bid >= 0:
                by_id.setdefault(bid, []).append((t, col))
    pos = np.arange(kp, dtype=np.float32) / max(1, kp - 1)
    stats = candidate_stats(pred_layer)
    feats = np.zeros((len(order), 2 * T + 3), dtype=np.float32)
    for i, bid in enumerate(order):
        seen = dict(by_id.get(bid, []))
        for t in range(T):
            if t in seen:
                col = seen[t]
                if col < kp:
                    feats[i, 2 * t] = pos[col]
                    feats[i, 2 * t + 1] = 1.0
        votes, mrr, best = stats.get(bid, (0, 0.0, kp))
        feats[i, 2 * T] = votes / T
        feats[i, 2 * T + 1] = mrr
        feats[i, 2 * T + 2] = 1.0 - best / max(1, kp - 1)
    return feats


def build_samples(traces: list[dict], layer: int, budget: int, min_candidates: int = 8,
                  max_steps: int | None = None) -> list[Sample]:
    """Collect one Sample per (trace, step) for a layer.

    Steps where the layer selects nothing, or where too few candidates survive, are
    dropped: they carry no ranking signal.
    """
    samples: list[Sample] = []
    for tr in traces:
        own, pred = tr["own"], tr["pred"]
        steps = range(own.shape[0]) if max_steps is None else range(min(own.shape[0], max_steps))
        for s in steps:
            target = own[s, layer]
            target = target[target >= 0]
            if target.size == 0:
                continue
            order = candidate_order(pred[s, layer])[:budget]
            if len(order) < min_candidates:
                continue
            samples.append(Sample(feats=features_for(pred[s, layer], order),
                                  ids=np.asarray(order, dtype=np.int64),
                                  member=np.isin(order, target).astype(np.float32)))
    return samples


def recall_at(ranked_ids, target: np.ndarray, k: int) -> float:
    """Share of the true top-k recovered by the top-k of a ranked id list."""
    target = {int(x) for x in target if x >= 0}
    if not target:
        return 1.0
    return len({int(x) for x in np.asarray(ranked_ids)[:k]} & target) / len(target)


class BlockHead:
    """Per-layer re-ranking head. Scores candidate blocks; higher is better."""

    def __init__(self, n_features: int, hidden: int = 64, depth: int = 1, dropout: float = 0.0):
        import torch.nn as nn

        self.n_features = n_features
        blocks: list = [nn.Linear(n_features, hidden), nn.ReLU()]
        if dropout > 0:
            blocks.append(nn.Dropout(dropout))
        for _ in range(depth - 1):
            blocks += [nn.Linear(hidden, hidden), nn.ReLU()]
            if dropout > 0:
                blocks.append(nn.Dropout(dropout))
        blocks.append(nn.Linear(hidden, 1))
        self.net = nn.Sequential(*blocks)

    def forward(self, feats):
        return self.net(feats).squeeze(-1)

    def predict_topk(self, feats, ids, k: int):
        """Top-k candidate ids for one step, highest score first."""
        import torch

        with torch.no_grad():
            scores = self.forward(torch.from_numpy(np.asarray(feats, dtype=np.float32))).numpy()
        order = np.argsort(-scores, kind="stable")
        return np.asarray(ids, dtype=np.int64)[order[: min(k, len(order))]]

    def state(self) -> dict:
        import torch.nn as nn

        first = next(self.net.parameters())
        return {"n_features": self.n_features,
                "hidden": first.shape[0],
                "depth": sum(isinstance(m, nn.Linear) for m in self.net) - 1,
                "net": {k: v.detach().cpu().numpy().tolist() for k, v in self.net.state_dict().items()}}

    @classmethod
    def from_state(cls, state: dict) -> "BlockHead":
        import torch

        head = cls(state["n_features"], state.get("hidden", 64), state.get("depth", 1))
        head.net.load_state_dict({k: torch.tensor(v) for k, v in state["net"].items()})
        return head


def save_predictors(heads: dict[int, BlockHead], path: str, meta: dict) -> None:
    """Write heads plus their config to one JSON file."""
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    payload = dict(meta=meta, heads={str(layer): head.state() for layer, head in heads.items()})
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh)


def load_predictors(path: str) -> tuple[dict[int, BlockHead], dict]:
    """Read heads written by save_predictors."""
    with open(path, encoding="utf-8") as fh:
        payload = json.load(fh)
    heads = {int(layer): BlockHead.from_state(state) for layer, state in payload["heads"].items()}
    return heads, payload.get("meta", {})


def uncached(predicted, cached: set[int], k: int):
    """The blocks to fetch: predicted ids not already cached, in prediction order.

    MFlashKV's read set minus HBM hits: attention consumes `predicted`, the planner
    splits it into hits and misses, and only the misses reach the SSD.
    """
    return np.asarray([int(b) for b in predicted if int(b) not in cached][:k], dtype=np.int64)
"""Trained per-layer heads (pocketkv.predict) as a simulator prefetch source, without torch.

A head re-ranks the union of the lookahead taps it was trained on, so its ranking
exists only once the latest of them is ready. A head trained with --min-depth d reads
taps dA..4M and issues at the dM point (head:1M uses every tap and issues last).
Comparing head:dM against tap:dM at the same budget isolates what training adds.
"""
from __future__ import annotations

import json

import numpy as np

from pocketkv.predict.model import TAP_NAMES, candidate_order, features_for, mask_taps


def load_heads(path: str) -> tuple[dict[int, list[tuple[np.ndarray, np.ndarray]]], dict]:
    """{layer: [(W, b), ...]} for each Linear in order, plus the file's meta."""
    with open(path, encoding="utf-8") as fh:
        payload = json.load(fh)
    heads = {}
    for layer, state in payload["heads"].items():
        net = state["net"]
        idx = sorted({int(k.split(".")[0]) for k in net})
        heads[int(layer)] = [(np.asarray(net[f"{i}.weight"], np.float32), np.asarray(net[f"{i}.bias"], np.float32))
                             for i in idx]
    return heads, payload.get("meta", {})


def score(linears: list[tuple[np.ndarray, np.ndarray]], feats: np.ndarray) -> np.ndarray:
    x = feats
    for i, (w, b) in enumerate(linears):
        x = x @ w.T + b
        if i < len(linears) - 1:
            x = np.maximum(x, 0.0)
    return x[:, 0]


def head_rank(pred: np.ndarray, heads: dict, budget: int, keep: int) -> np.ndarray:
    """[S, L, keep] block ids ranked by each layer's head; -1 where no head or candidates.

    pred: [S, L, T, k'] recorded tap predictions. budget: candidates pooled per step,
    as in training. keep: ids kept per (step, layer), the largest prefetch budget.
    """
    S, L = pred.shape[:2]
    out = np.full((S, L, keep), -1, dtype=np.int64)
    for layer, linears in heads.items():
        if layer >= L:
            raise ValueError(f"head for layer {layer}, but traces have {L} layers")
        for s in range(S):
            order = candidate_order(pred[s, layer])[:budget]
            if not order:
                continue
            sc = score(linears, features_for(pred[s, layer], order))
            ids = np.asarray(order, dtype=np.int64)[np.argsort(-sc, kind="stable")][:keep]
            out[s, layer, : len(ids)] = ids
    return out


def issue_tap(meta: dict) -> str:
    """The tap point at which these heads can issue: the latest tap they read."""
    return meta.get("issue_tap") or f"{int(meta.get('min_depth', 1))}M"


def _rank_one(args):
    pred, taps, heads, budget, keep, min_depth = args
    return head_rank(mask_taps(pred, taps, min_depth), heads, budget, keep)


def attach(traces: list, path: str, keep: int, pool=None) -> str:
    """Add this heads file's ranking to every trace's head_rank[issue tap]. Returns the issue tap."""
    heads, meta = load_heads(path)
    if list(meta.get("taps", TAP_NAMES)) != list(TAP_NAMES):
        raise ValueError(f"heads were trained on taps {meta.get('taps')}, expected {list(TAP_NAMES)}")
    for tr in traces:
        if meta.get("model") and tr.model and meta["model"] != tr.model:
            raise ValueError(f"heads are for {meta['model']} but {tr.name} was recorded on {tr.model}")
    tap = issue_tap(meta)
    jobs = [(tr.pred, tr.taps, heads, int(meta.get("budget", 512)), keep, int(meta.get("min_depth", 1)))
            for tr in traces]
    ranks = pool.map(_rank_one, jobs) if pool is not None else [_rank_one(j) for j in jobs]
    for tr, r in zip(traces, ranks):
        if tr.head_rank is None:
            tr.head_rank = {}
        if tap in tr.head_rank:
            raise ValueError(f"two heads files issue at {tap}; give each a different --min-depth")
        tr.head_rank[tap] = r
    return tap

"""Summarize traces: per-layer recall of each lookahead predictor, plus accuracy.

recall(layer, predictor, k') = |top-k' prediction  intersect  own top-k| / |own top-k|,
averaged over decode steps (steps where every candidate is selected are skipped).
Predictors: the taps in TAPS (Janus-style training-free lookahead) and "prev"
(the previous decode step's own selection, SolidAttention-style temporal reuse).

  python -m pocketkv.trace.analyze ~/pocketkv_traces/q15b
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np


def file_recalls(path: str, budgets: list[float]):
    """Return meta and {(predictor, budget): [L, n_steps] recall} for one trace file."""
    z = np.load(path)
    meta = json.loads(str(z["meta"]))
    own, pred, n_cand = z["own"].astype(np.int32), z["pred"].astype(np.int32), z["n_cand"]
    k = own.shape[-1]
    keep = n_cand > k
    own, pred = own[keep], pred[keep]
    S, L, T, B, kp = pred.shape
    out = {}
    hits = np.zeros((S, L, T, B, kp), dtype=bool)
    for s in range(S):
        o = own[s]  # [L, B, k]
        hits[s] = (pred[s][..., None] == o[:, None, :, None, :]).any(-1) & (pred[s] >= 0)
    n_own = np.maximum((own >= 0).sum(-1), 1)  # [S, L, B]
    cum = hits.cumsum(-1)
    for budget in budgets:
        kk = min(kp, int(round(budget * k)))
        r = cum[..., kk - 1] / n_own[:, :, None, :]  # [S, L, T, B]
        for t, tap in enumerate(meta["taps"]):
            out[(tap, budget)] = r[:, :, t, :].mean(-1).T  # [L, S]
    if S > 1:  # previous step's own selection as the prediction (budget k only)
        prev = np.stack([(own[s][..., None] == own[s - 1][:, :, None, :]).any(-1) & (own[s] >= 0)
                         for s in range(1, S)])  # [S-1, L, B, k]
        out[("prev", 1.0)] = (prev.sum(-1) / n_own[1:]).mean(-1).T
    return meta, out


def accuracy_table(results_path: str) -> None:
    acc = defaultdict(list)
    for line in open(results_path, encoding="utf-8"):
        r = json.loads(line)
        acc[(r["task"], r["context"], r["attn"])].append(r["score"])
    print("\nAccuracy (mean score, n)")
    for (task, ctx, attn), v in sorted(acc.items()):
        print(f"  {task:14s} ctx={ctx:6d} {attn:6s}  {np.mean(v):.3f}  (n={len(v)})")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trace_dir")
    ap.add_argument("--budgets", nargs="+", type=float, default=[1.0, 1.5, 2.0], help="k' as multiples of k")
    ap.add_argument("--plot", action="store_true", help="write recall_heatmap.png")
    args = ap.parse_args(argv)
    d = os.path.expanduser(args.trace_dir)

    merged: dict = defaultdict(list)
    files = sorted(glob.glob(os.path.join(d, "*.npz")))
    for f in files:
        _, rec = file_recalls(f, args.budgets)
        for key, v in rec.items():
            merged[key].append(v)
    if files:
        per_layer = {key: np.concatenate(v, axis=1).mean(1) for key, v in merged.items()}  # [L]
        L = len(next(iter(per_layer.values())))
        print(f"{len(files)} trace files, {L} layers. Recall of own top-k (layers with a source only).")
        print(f"{'predictor':>9s} {'k_prime':>7s} {'mean':>6s} {'median':>6s} {'worst':>6s} {'worst_layer':>11s} "
              f"{'std':>6s}")
        rows = []
        for (p, b), r in sorted(per_layer.items(), key=lambda x: (x[0][1], x[0][0])):
            first = int(p[0]) if p[0].isdigit() else 0
            v = r[first:]  # layers l < d have no tap source
            w = int(np.argmin(v)) + first
            print(f"{p:>9s} {b:>6.1f}k {v.mean():6.3f} {np.median(v):6.3f} {v.min():6.3f} {w:>11d} {v.std():6.3f}")
            rows += [dict(predictor=p, budget=b, layer=i, recall=float(x)) for i, x in enumerate(r)]
        with open(os.path.join(d, "recall_per_layer.json"), "w") as fh:
            json.dump(rows, fh)
        if args.plot:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            keys = [key for key in sorted(per_layer) if key[1] == 1.0]
            mat = np.stack([per_layer[key] for key in keys])
            fig, ax = plt.subplots(figsize=(12, 0.5 * len(keys) + 1.5))
            im = ax.imshow(mat, aspect="auto", vmin=0.5, vmax=1.0, cmap="viridis")
            ax.set_yticks(range(len(keys)), [key[0] for key in keys])
            ax.set_xlabel("target layer")
            ax.set_title("Recall of the layer's own top-k (k' = k)")
            fig.colorbar(im, ax=ax)
            fig.tight_layout()
            fig.savefig(os.path.join(d, "recall_heatmap.png"), dpi=130)
            print(f"wrote {os.path.join(d, 'recall_heatmap.png')}")
    res = os.path.join(d, "results.jsonl")
    if os.path.exists(res):
        accuracy_table(res)


if __name__ == "__main__":
    main()

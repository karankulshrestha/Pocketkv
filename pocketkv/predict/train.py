"""Train one re-ranking head per layer from recorded selection traces.

Traces come from `python -m pocketkv.trace.record --record`. Each .npz holds
  own  [S, L, B, k]     the layer's own top-k blocks per decode step (the labels)
  pred [S, L, T, B, k'] ranked predictions from each lookahead tap (the features)
  n_cand [S]            candidate blocks competing for top-k at that step

For every layer we pool its tap predictions into a candidate set, score each
candidate with a small MLP, and train with a margin ranking loss: true read-set
members must outrank non-members. Training is per layer and independent.

  python -m pocketkv.predict.train --traces ~/pocketkv_traces/natural \
      --out ~/pocketkv_traces/predictors --budget 512 --epochs 8
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import time

import numpy as np

from pocketkv.predict.model import (BlockHead, HeadConfig, Sample, TAP_NAMES, build_samples,
                                    mask_taps, recall_at, save_predictors)


def load_traces(paths: list[str]) -> list[dict]:
    """Read recorded .npz traces into the dict shape build_samples expects."""
    traces = []
    for path in paths:
        z = np.load(path)
        meta = json.loads(str(z["meta"]))
        own = z["own"].astype(np.int64)  # [S, L, B, k]
        pred = z["pred"].astype(np.int64)  # [S, L, T, B, k']
        if own.shape[2] != 1 or pred.shape[3] != 1:
            raise ValueError(f"{path}: batch dimension must be 1, got {own.shape[2]}")
        traces.append(dict(own=own[:, :, 0], pred=pred[:, :, :, 0], taps=meta["taps"], meta=meta, path=path))
    return traces


def split(traces: list[dict], holdout: float, seed: int) -> tuple[list[dict], list[dict]]:
    """Shuffle traces and hold out a fraction for evaluation."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(traces))
    cut = max(1, int(round(len(traces) * holdout))) if holdout > 0 else 0
    return [traces[i] for i in order[cut:]], [traces[i] for i in order[:cut]]


def rank_loss(scores, member, margin: float = 1.0):
    """Margin ranking loss for one step: member scores must beat non-member scores.

    Averaged over positive x negative pairs; zero when a step has only one class.
    """
    import torch

    pos = scores[member > 0.5]
    neg = scores[member < 0.5]
    if pos.numel() == 0 or neg.numel() == 0:
        return scores.sum() * 0.0
    return torch.relu(margin - (pos[:, None] - neg[None, :])).mean()


def train_layer(samples: list[Sample], cfg: HeadConfig, epochs: int, lr: float, batch: int,
                seed: int, log_every: int = 0) -> BlockHead:
    """Train one layer's head. Batches pack whole steps, never rows across steps."""
    import torch

    torch.manual_seed(seed)
    head = BlockHead(samples[0].n_features, cfg.hidden, cfg.depth, cfg.dropout)
    opt = torch.optim.Adam(head.net.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    gen = torch.Generator().manual_seed(seed)
    for epoch in range(epochs):
        order = torch.randperm(len(samples), generator=gen)
        total, seen = 0.0, 0
        for start in range(0, len(samples), batch):
            chunk = [samples[int(i)] for i in order[start:start + batch]]
            feats = torch.from_numpy(np.concatenate([s.feats for s in chunk]))
            member = torch.from_numpy(np.concatenate([s.member for s in chunk]))
            loss = rank_loss(head.forward(feats), member)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(chunk)
            seen += len(chunk)
        scheduler.step()
        if log_every and (epoch + 1) % log_every == 0:
            print(f"    epoch {epoch + 1}/{epochs} loss {total / max(1, seen):.4f}", flush=True)
    return head


def evaluate(head: BlockHead, samples: list[Sample], k: int) -> dict:
    """Recall of the true top-k when the head ranks candidates, plus the union baseline."""
    learned, union = [], []
    for s in samples:
        target = s.target
        learned.append(recall_at(head.predict_topk(s.feats, s.ids, k), target, k))
        union.append(recall_at(s.ids[:k], target, k))  # raw tap-agreement order
    return dict(recall=float(np.mean(learned)) if learned else 0.0,
                union_recall=float(np.mean(union)) if union else 0.0,
                steps=len(learned))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--traces", default=os.path.join(os.environ.get("POCKETKV_TRACES") or "~/pocketkv_traces", "natural"),
                    help="directory of recorded .npz traces, or one explicit file")
    ap.add_argument("--out", required=True, help="output JSON for the trained heads")
    ap.add_argument("--budget", type=int, default=512, help="candidate blocks pooled per step and layer")
    ap.add_argument("--top-k", type=int, default=128, help="blocks to rank into (the read set size)")
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--depth", type=int, default=1)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=16, help="steps packed per gradient update")
    ap.add_argument("--holdout", type=float, default=0.2, help="fraction of traces held out for evaluation")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--layers", nargs="*", type=int, help="subset of layers to train (default all)")
    ap.add_argument("--max-steps", type=int, help="decode steps per trace to use (default all)")
    ap.add_argument("--log-every", type=int, default=2)
    ap.add_argument("--min-depth", type=int, default=1, choices=[1, 2, 3, 4],
                    help="use only taps at least this many layers back, so prefetches can issue earlier")
    args = ap.parse_args(argv)

    if os.path.isfile(args.traces):
        paths = [args.traces]
    else:
        paths = sorted(glob.glob(os.path.join(os.path.expanduser(args.traces), "*.npz")))
    if not paths:
        ap.error(f"no .npz traces found in {args.traces}")
    traces = load_traces(paths)
    models = sorted({str(t["meta"].get("model")) for t in traces})
    if len(models) != 1:
        ap.error(f"traces come from more than one model: {models}; heads must be trained per model")
    for t in traces:
        t["pred"] = mask_taps(t["pred"], t["taps"], args.min_depth)
    n_layers = traces[0]["own"].shape[1]
    layers = args.layers if args.layers else list(range(n_layers))
    cfg = HeadConfig(args.hidden, args.depth, args.dropout)
    train_set, eval_set = split(traces, args.holdout, args.seed)
    print(f"{models[0]}: {len(traces)} traces, {n_layers} layers, training on {len(train_set)}", flush=True)

    heads: dict[int, BlockHead] = {}
    report: dict[str, dict] = {}
    for layer in layers:
        t0 = time.perf_counter()
        train_samples = build_samples(train_set, layer, args.budget, max_steps=args.max_steps)
        if not train_samples:
            print(f"layer {layer:3d}  skipped, no usable samples", flush=True)
            continue
        head = train_layer(train_samples, cfg, args.epochs, args.lr, args.batch, args.seed + layer,
                           log_every=args.log_every)
        heads[layer] = head
        row: dict = dict(train_steps=len(train_samples), seconds=round(time.perf_counter() - t0, 1))
        if eval_set:
            eval_samples = build_samples(eval_set, layer, args.budget, max_steps=args.max_steps)
            row.update(evaluate(head, eval_samples, args.top_k))
        report[str(layer)] = row
        summary = " ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items())
        print(f"layer {layer:3d}  {summary}", flush=True)

    meta = dict(model=models[0], n_layers=n_layers, taps=list(TAP_NAMES), min_depth=args.min_depth,
                issue_tap=f"{args.min_depth}M", top_k=args.top_k, budget=args.budget, config=cfg.as_dict(),
                epochs=args.epochs, lr=args.lr, batch=args.batch, seed=args.seed,
                n_train_traces=len(train_set), n_eval_traces=len(eval_set),
                eval_traces=[os.path.basename(t["path"]) for t in eval_set],
                source_traces=[os.path.basename(p) for p in paths], report=report)
    save_predictors(heads, args.out, meta)
    print(f"wrote {len(heads)} heads to {args.out}")


if __name__ == "__main__":
    main()
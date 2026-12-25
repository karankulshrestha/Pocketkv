"""Run RULER-style prompts through MiniQwen2, score them, and optionally record traces.

A trace file (.npz) holds, for every decode step:
  own    [S, L, B, k]       the layer's own top-k blocks (what sparse attention reads)
  pred   [S, L, T, B, k']   ranked predictions from each lookahead tap in TAPS (-1 = none)
  pos    [S]                 decode position, n_cand [S] candidate blocks competing for top-k
The previous-step (SolidAttention-style) predictor is own[t-1], so it is not stored.

  python -m pocketkv.trace.record --attn sparse --record --tasks niah_single vt \
      --contexts 8192 16384 --samples 4 --steps 128 --out ~/pocketkv_traces/q15b
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch
from transformers import AutoTokenizer

from pocketkv.eval import longbench
from pocketkv.eval.ruler import TASKS, make_sample, score
from pocketkv.index.quest import SparseConfig
from pocketkv.model.qwen2 import TAPS, MiniQwen2


class TraceRecorder:
    def __init__(self, k_pred: int):
        self.k_pred = k_pred
        self.pos, self.n_cand, self.own, self.pred = [], [], [], []

    def add_step(self, pos: int, n_cand: int, own: torch.Tensor, pred: torch.Tensor) -> None:
        self.pos.append(pos)
        self.n_cand.append(n_cand)
        self.own.append(own.cpu().numpy())
        self.pred.append(pred.cpu().numpy())

    def save(self, path: str, meta: dict) -> None:
        dt = np.int16 if max(self.n_cand, default=0) + 64 < np.iinfo(np.int16).max else np.int32
        np.savez_compressed(path, pos=np.asarray(self.pos, np.int32), n_cand=np.asarray(self.n_cand, np.int32),
                            own=np.stack(self.own).astype(dt), pred=np.stack(self.pred).astype(dt),
                            meta=np.array(json.dumps(meta)))


def _eos_ids(engine: MiniQwen2, tok) -> list[int]:
    eos = engine.hf.generation_config.eos_token_id
    ids = set(eos if isinstance(eos, list) else [eos])
    ids.add(tok.convert_tokens_to_ids("<|im_end|>"))
    return sorted(i for i in ids if i is not None)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct", help="checkpoint; heads only fit this model")
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--tasks", nargs="+", default=["niah_single", "niah_multikey", "vt"], choices=TASKS)
    ap.add_argument("--contexts", nargs="+", type=int, default=[8192])
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=32, help="decode steps (new tokens) per prompt")
    ap.add_argument("--attn", choices=["dense", "sparse"], default="sparse")
    ap.add_argument("--record", action="store_true", help="save traces; decodes --steps tokens past EOS")
    ap.add_argument("--top-k", type=int, default=128)
    ap.add_argument("--k-pred", type=int, default=256, help="ranked predictions kept per tap (>= top-k)")
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--n-sink", type=int, default=4)
    ap.add_argument("--n-local", type=int, default=4)
    ap.add_argument("--haystack-file", default=None, help="natural-text haystack instead of RULER noise")
    ap.add_argument("--longbench", default=None, help="LongBench v2 data.json: also record real prompts")
    ap.add_argument("--longbench-samples", type=int, default=8, help="real prompts per context")
    ap.add_argument("--out", required=True, help="output directory (results.jsonl and traces)")
    args = ap.parse_args(argv)

    out_dir = os.path.expanduser(args.out)
    os.makedirs(out_dir, exist_ok=True)
    haystack = open(args.haystack_file, encoding="utf-8").read() if args.haystack_file else None
    cfg = SparseConfig(args.block_size, args.top_k, args.n_sink, args.n_local)
    tok = AutoTokenizer.from_pretrained(args.model)
    engine = MiniQwen2(args.model, max_len=max(args.contexts) + args.steps + 512, sparse=cfg,
                       use_sparse_attention=args.attn == "sparse", load_in_4bit=args.load_in_4bit)
    eos = _eos_ids(engine, tok)
    results = open(os.path.join(out_dir, "results.jsonl"), "a", encoding="utf-8")
    real = longbench.load(args.longbench) if args.longbench else []

    def prompts(ctx):
        for task in args.tasks:
            for i in range(args.samples):
                yield task, i, make_sample(task, tok, ctx, seed=args.seed * 100_000 + i, haystack=haystack), None
        if real:
            for i, (it, s) in enumerate(longbench.samples(real, tok, ctx, args.longbench_samples, seed=args.seed)):
                yield "longbench", i, s, it

    for ctx in args.contexts:
        for task, i, s, item in prompts(ctx):
            ids = torch.tensor([s.prompt_ids], device=engine.device)
            rec = TraceRecorder(args.k_pred) if args.record else None
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            new = engine.generate(ids, args.steps, eos, recorder=rec, ignore_eos=args.record)[0].tolist()
            torch.cuda.synchronize()
            secs = time.perf_counter() - t0
            answer = new[: next((j for j, t in enumerate(new) if t in eos), len(new))]
            text = tok.decode(answer)
            row = dict(model=args.model, attn=args.attn, task=task, context=ctx, prompt_tokens=len(s.prompt_ids),
                       sample=i, depth=round(s.depth, 3), answers=s.answers,
                       score=longbench.score(s, text) if item else score(s, text),
                       source=dict(id=item["_id"], domain=item["domain"]) if item else None,
                       output=text[:200], seconds=round(secs, 2), new_tokens=len(new), top_k=args.top_k)
            results.write(json.dumps(row) + "\n")
            results.flush()
            print(f"[{args.attn}] {task:14s} ctx={ctx:6d} #{i} score={row['score']:.2f} "
                  f"{secs:6.1f}s  {text[:60]!r}", flush=True)
            if rec is not None:
                meta = dict(row, load_in_4bit=args.load_in_4bit, taps=list(TAPS), block_size=cfg.block_size,
                            n_sink=cfg.n_sink, n_local=cfg.n_local, n_layers=engine.n_layers, k_pred=args.k_pred)
                rec.save(os.path.join(out_dir, f"{task}_{ctx}_{i}.npz"), meta)
    results.close()


if __name__ == "__main__":
    main()

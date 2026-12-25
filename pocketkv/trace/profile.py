"""Per-layer decode timeline on the GPU, for the simulator's compute windows.

For each (batch, context, attention mode) this records CUDA events at every
layer's A (input), S (selection done), M (pre-MLP) and E (end) points, relative
to step start, and keeps the median over timed steps. Decode timing does not
depend on KV values, so caches are filled with random keys instead of prefill.

  python -m pocketkv.trace.profile --batches 1 2 4 8 --contexts 8192 16384 32768 \
      --out ~/pocketkv_traces/profile_q15b.json
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

from pocketkv.index.quest import SparseConfig
from pocketkv.model.qwen2 import MiniQwen2


class EventTimer:
    def __init__(self):
        self.names: list[str] = []
        self.events: list[torch.cuda.Event] = []

    def mark(self, name: str) -> None:
        e = torch.cuda.Event(enable_timing=True)
        e.record()
        self.names.append(name)
        self.events.append(e)

    def times_ms(self) -> list[float]:
        self.events[-1].synchronize()
        t0 = self.events[0]
        return [t0.elapsed_time(e) for e in self.events]


@torch.inference_mode()
def profile_config(engine: MiniQwen2, batch: int, ctx: int, sparse_attn: bool, warmup: int, steps: int) -> dict:
    engine.allocate(batch, ctx + warmup + steps + 16)
    engine.use_sparse_attention = sparse_attn
    for li in range(engine.n_layers):
        engine.k_cache[li][:, :, :ctx].normal_()
        engine.v_cache[li][:, :, :ctx].normal_()
        engine.index[li].update(engine.k_cache[li], ctx)
    engine.length = ctx
    tok = torch.randint(0, 1000, (batch,), device=engine.device)
    marks, walls = [], []
    for i in range(warmup + steps):
        timer = EventTimer() if i >= warmup else None
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        engine.decode(tok, timer=timer)
        torch.cuda.synchronize()
        if timer is not None:
            walls.append((time.perf_counter() - t0) * 1e3)
            marks.append(timer.times_ms())
    names = timer.names
    med = np.median(np.asarray(marks), axis=0)
    per = {p: [float(med[j]) for j, nm in enumerate(names) if nm == p] for p in ("A", "S", "M", "E")}
    return dict(batch=batch, context=ctx, attn="sparse" if sparse_attn else "dense",
                step_ms=float(med[names.index("end")]), wall_ms=float(np.median(walls)), **per)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--batches", nargs="+", type=int, default=[1, 2, 4, 8])
    ap.add_argument("--contexts", nargs="+", type=int, default=[8192, 16384, 32768])
    ap.add_argument("--attn", nargs="+", default=["sparse", "dense"], choices=["sparse", "dense"])
    ap.add_argument("--top-k", type=int, default=128)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--max-kv-gb", type=float, default=3.5, help="skip configs whose KV cache exceeds this")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    engine = MiniQwen2(args.model, max_len=1024, sparse=SparseConfig(top_k=args.top_k),
                       load_in_4bit=args.load_in_4bit)
    rows = []
    for b in args.batches:
        for ctx in args.contexts:
            gb = b * ctx * engine.kv_bytes_per_token() / 2**30
            if gb > args.max_kv_gb:
                print(f"skip batch={b} ctx={ctx}: KV {gb:.1f} GB > {args.max_kv_gb}")
                continue
            for mode in args.attn:
                r = profile_config(engine, b, ctx, mode == "sparse", args.warmup, args.steps)
                rows.append(r)
                lay = np.diff(r["A"] + [r["E"][-1]]).mean()
                print(f"batch={b} ctx={ctx:6d} {mode:6s} step={r['step_ms']:7.2f} ms  wall={r['wall_ms']:7.2f} ms  "
                      f"layer={lay:.3f} ms", flush=True)
    out = os.path.expanduser(args.out)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w") as fh:
        json.dump(dict(model=args.model, top_k=args.top_k, n_layers=engine.n_layers,
                       kv_bytes_per_token=engine.kv_bytes_per_token(), rows=rows), fh, indent=1)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

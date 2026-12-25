"""Benchmark sparse attention with KV in VRAM and on SSD.

Checks that every SSD configuration produces exactly the same tokens as "vram"
when a VRAM reference is requested. Omit vram for SSD-only capacity runs.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import statistics
import tempfile
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

from pocketkv import TAPS
from pocketkv.cli import add_block_arguments, add_model_arguments
from pocketkv.eval.ruler import TASKS, make_sample, score
from pocketkv.runtime import require_gpu
from pocketkv.index.quest import SparseConfig
from pocketkv.store.engine import OffloadedQwen2
from pocketkv.store.native import DEFAULT_BACKEND, NATIVE_BACKEND

DEFAULT_CONFIGS = ("vram", "ondemand", "auto", "1Ax1", "2Mx1")


def add_io_arguments(parser):
    parser.add_argument("--backend", choices=sorted({DEFAULT_BACKEND, NATIVE_BACKEND}), default=DEFAULT_BACKEND)
    parser.add_argument("--prefetch-limit", type=int, default=8,
                        help="maximum uncached predictions per layer and request, 0 disables lookahead")


def parse(cfg: str):
    if cfg == "auto":
        return cfg
    if cfg in ("vram", "ondemand"):
        return None
    tap, _, mult = cfg.partition("x")
    if tap not in TAPS or not mult or not math.isfinite(float(mult)) or float(mult) <= 0:
        raise ValueError(f"invalid policy {cfg!r}, try ondemand, auto or 1Ax1")
    return (tap, float(mult))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--context", type=int, default=16384)
    ap.add_argument("--batch", type=int, default=1, help="copies of the prompt decoded together")
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--quota", type=int, help="GPU history tokens per layer (default 4096, adaptive 8192)")
    add_block_arguments(ap)
    add_model_arguments(ap)
    ap.add_argument("--task", default="niah_single", choices=TASKS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--configs", nargs="+", default=DEFAULT_CONFIGS)
    ap.add_argument("--torch-predictor", action="store_true", help="use PyTorch instead of NVRTC scoring")
    ap.add_argument("--kv-path", type=Path, help="new dedicated KV file (removed unless --keep-cache)")
    ap.add_argument("--keep-cache", action="store_true", help="retain the specified KV file")
    ap.add_argument("--overwrite", action="store_true", help="replace an existing dedicated KV file")
    ap.add_argument("--hi-threads", type=int, default=16)
    ap.add_argument("--lo-threads", type=int, default=8)
    add_io_arguments(ap)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    if args.steps < 2 or args.prefetch_limit < 0 or min(args.batch, args.context, args.lo_threads, args.hi_threads) < 1:
        ap.error("use positive sizes, at least two generated tokens and a nonnegative prefetch limit")
    if args.quota is None:
        args.quota = 8192 if args.adaptive_blocks else 4096
    try:
        args.sparse = SparseConfig.for_model(args.model, args.quota, adaptive_blocks=args.adaptive_blocks,
                                              top_k=args.top_k, coverage=args.coverage)
        for cfg in args.configs:
            parse(cfg)
    except ValueError as exc:
        ap.error(str(exc))
    if "vram" in args.configs and args.configs[0] != "vram":
        ap.error("place vram first for a reference comparison")
    if (args.keep_cache or args.overwrite) and args.kv_path is None:
        ap.error("--keep-cache and --overwrite require --kv-path")
    if args.overwrite and not args.keep_cache:
        ap.error("--overwrite requires --keep-cache to avoid deleting an existing file")
    if args.kv_path:
        args.kv_path = args.kv_path.expanduser()
        if args.kv_path.resolve() == Path(args.out).expanduser().resolve():
            ap.error("use different paths for the results and the KV file")
        if args.kv_path.exists() and not args.overwrite:
            ap.error("KV path already exists, choose a new path or use --overwrite --keep-cache")
    require_gpu()
    if args.kv_path is None:
        with tempfile.TemporaryDirectory(prefix="pocketkv-", dir=Path.home()) as tmp:
            run(args, Path(tmp) / "kv.bin")
    else:
        run(args, args.kv_path)


def run(args, kv_path: Path) -> None:
    tok = AutoTokenizer.from_pretrained(args.model)
    s = make_sample(args.task, tok, args.context, seed=args.seed)
    with contextlib.ExitStack() as stack:
        eng = OffloadedQwen2(
            args.model, max_len=args.context + args.steps + 64, batch=args.batch,
            sparse=args.sparse, kv_path=str(kv_path), quota_tokens=args.quota,
            hi_threads=args.hi_threads, lo_threads=args.lo_threads,
            backend=args.backend, prefetch_limit=args.prefetch_limit,
            fused=not args.torch_predictor, overwrite=args.overwrite,
            load_in_4bit=args.load_in_4bit,
        )
        if not args.keep_cache:
            stack.callback(kv_path.unlink, missing_ok=True)
        stack.callback(eng.close)
        eos = eng.hf.generation_config.eos_token_id
        eos = eos if isinstance(eos, list) else [eos]
        ids = torch.tensor([s.prompt_ids] * args.batch, device=eng.device)
        ref, rows = None, []
        if eng.fused and args.prefetch_limit and any(parse(c) for c in args.configs):
            from pocketkv.store.fused import _compile
            _compile(ids.device)  # keep JIT setup out of decode and calibration
        for cfg in args.configs:
            eng.offload, eng.prefetch = cfg != "vram", parse(cfg)
            eng.reset()  # release the previous mode's allocations before measuring
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            new = eng.generate(ids, args.steps, eos, ignore_eos=True)
            toks = new.tolist()
            eng.cache.drain()
            wall = time.perf_counter() - start
            if cfg == "vram":
                ref = toks
            st = eng.cache.stats
            n_steps = len(eng.step_times)
            steady = eng.step_times[2:] or eng.step_times
            ans = toks[0][: next((j for j, t in enumerate(toks[0]) if t in eos), len(toks[0]))]
            pool = eng.cache.pool
            kv = eng.k_cache[0].shape[2] * args.batch * eng.kv_bytes_per_token()
            if pool is not None:
                kv += pool.numel() * pool.element_size()
            del pool
            row = dict(config=cfg, context=len(s.prompt_ids), batch=args.batch, quota=args.quota,
                       top_k=eng.sparse.top_k, min_blocks=eng.sparse.min_blocks,
                       coverage=eng.sparse.coverage if args.adaptive_blocks else None, **eng.block_stats(),
                       gpu=torch.cuda.get_device_name(), dtype=str(eng.dtype), torch=str(torch.__version__),
                       context_target=args.context,
                       backend=args.backend if eng.offload else None, prefetch_limit=args.prefetch_limit,
                       model=args.model, load_in_4bit=args.load_in_4bit, task=args.task, seed=args.seed, generated_tokens=args.steps,
                       hi_threads=args.hi_threads, lo_threads=args.lo_threads,
                       peak_allocated_mib=round(torch.cuda.max_memory_allocated() / 2**20, 2),
                       resident_mib=round(torch.cuda.memory_allocated() / 2**20, 2),
                       gpu_kv_mib=round(kv / 2**20, 2),
                       request_s=round(wall, 3),
                       read_blocks=st["corrective"] + st["prefetch_reads"],
                       unused_prefetch=st["evicted_unused"],
                       early_h2d_blocks=st["early_h2d_blocks"], early_h2d_hits=st["early_h2d_hits"],
                       auto_steps=eng.adaptive.used, auto_enabled=eng.adaptive.enabled,
                       fused_predictor=eng.fused and bool(eng.prefetch),
                       step_ms_median=round(1e3 * statistics.median(steady), 2),
                       step_ms_mean=round(1e3 * statistics.mean(steady), 2),
                       tokens_per_s=round(args.batch / statistics.mean(steady), 1),
                       identical_to_vram=toks == ref if ref is not None else None, score=score(s, tok.decode(ans)),
                       io_wait_ms_per_step=round(1e3 * st["io_wait_s"] / max(n_steps, 1), 2),
                       corrective_per_step=round(st["corrective"] / max(n_steps, 1), 1),
                       prefetch_per_step=round(st["prefetch_reads"] / max(n_steps, 1), 1),
                       prefetch_hits_per_step=round(st["prefetch_hits"] / max(n_steps, 1), 1),
                       prefetch_late_per_step=round(st["prefetch_late"] / max(n_steps, 1), 1),
                       hits_per_step=round(st["hits"] / max(n_steps, 1), 1),
                       sync_ms=round(1e3 * eng.timing["sync_s"] / max(n_steps, 1), 2),
                       prefetch_issue_ms=round(1e3 * eng.timing["prefetch_issue_s"] / max(n_steps, 1), 2),
                       upload_ms=round(1e3 * st["upload_s"] / max(n_steps, 1), 2),
                       cache_python_ms=round(1e3 * (eng.timing["acquire_s"] - st["io_wait_s"] - st["upload_s"])
                                             / max(n_steps, 1), 2),
                       ssd_mb_written=round(eng.store.bytes_written / 1e6, 1), offload_write_s=round(eng.offload_s, 2))
            eng.store.bytes_written = 0
            rows.append(row)
            print(json.dumps(row), flush=True)
    out = os.path.expanduser(args.out)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w") as stream:
        json.dump(rows, stream, indent=1)
    if any(row["identical_to_vram"] is False for row in rows):
        raise AssertionError("output differs from sparse VRAM reference")


if __name__ == "__main__":
    main()

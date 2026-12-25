"""Instrument the README workload for correctness and recall, separately from timing.

Run from the project root with python -m analysis.verify on a CUDA machine.
"""
import argparse
import json
import tempfile
from collections import Counter
from pathlib import Path

import torch
import transformers

from pocketkv.eval.ruler import make_sample
from pocketkv.index.quest import SparseConfig
from pocketkv.store.bench import DEFAULT_CONFIGS, add_io_arguments, parse
from pocketkv.store.engine import OffloadedQwen2
from pocketkv.store.native import DEFAULT_BACKEND


def check(path, backend=DEFAULT_BACKEND, prefetch_limit=8):
    model = "Qwen/Qwen2.5-1.5B-Instruct"
    tok = transformers.AutoTokenizer.from_pretrained(model)
    sample = make_sample("niah_single", tok, 16384, seed=0)
    ids = torch.tensor([sample.prompt_ids], device="cuda")
    eng = OffloadedQwen2(model, max_len=16384 + 48 + 64, sparse=SparseConfig(), kv_path=path,
                         backend=backend, prefetch_limit=prefetch_limit)
    cache = eng.cache
    prefetch, acquire, read = cache.prefetch, cache.acquire, cache._read
    pending, counts, logits = {}, Counter(), []

    def observe_prediction(layer, rows):
        # Capture the entire predicted set, including cache hits suppressed by prefetch.
        key = (eng.length, layer)
        assert key not in pending
        pending[key] = set(rows[0]), set()
        return prefetch(layer, rows)

    def observe_read(items, pool, n_threads):
        # Inspect submitted blocks after residency filtering and budgeting.
        if pool is cache.lo:
            for (layer, _, block), _slot in items:
                pending[eng.length, layer][1].add(block)
        return read(items, pool, n_threads)

    def observe_selection(layer, rows):
        pair = pending.pop((eng.length, layer), None)
        if pair is not None:
            predicted, issued = pair
            selected = set(rows[0])
            counts.update(eligible_selections=len(selected), predictions=len(predicted),
                          overlap=len(selected & predicted), issued=len(issued),
                          issued_needed_same_step=len(selected & issued))
        return acquire(layer, rows)

    cache.prefetch, cache.acquire, cache._read = observe_prediction, observe_selection, observe_read
    hook = eng.lm_head.register_forward_hook(lambda module, args, out: logits.append(out.detach()))
    result = dict(model=model, gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                  dtype=str(eng.dtype), transformers=transformers.__version__, prompt_tokens=ids.shape[1],
                  backend=backend, prefetch_limit=prefetch_limit, runs={})
    try:
        for name in DEFAULT_CONFIGS:
            counts.clear()
            logits.clear()
            eng.offload, eng.prefetch = name != "vram", parse(name)
            tokens = eng.generate(ids, 48, ignore_eos=True)
            scores = torch.stack(logits)
            assert len(scores) == 48 and not pending and torch.isfinite(scores).all()
            if name == "vram":
                ref_tokens, ref_scores = tokens, scores
            st = cache.stats
            assert counts["issued"] == st["prefetch_reads"], (name, counts, st)
            if name != "auto" and eng.prefetch and prefetch_limit:
                assert counts["eligible_selections"] == len(eng.step_times) * (eng.n_layers - int(name[0])) * eng.sparse.top_k
            result["runs"][name] = dict(
                matched_tokens=int((tokens == ref_tokens).sum()),
                equal_logit_bits=torch.equal(scores.view(torch.uint8), ref_scores.view(torch.uint8)),
                logits_shape=list(scores.shape), **counts,
                **{k: v for k, v in st.items() if isinstance(v, int)})
    finally:
        hook.remove()
        eng.close()
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    add_io_arguments(parser)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(dir=Path.home()) as tmp:
        result = check(str(Path(tmp) / "kv.bin"), args.backend, args.prefetch_limit)
        print(json.dumps(result, indent=2))
        if not all(x["matched_tokens"] == 48 and x["equal_logit_bits"] for x in result["runs"].values()):
            raise SystemExit("token or logit mismatch")

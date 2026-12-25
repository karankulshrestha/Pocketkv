"""GPU check: SSD-offloaded sparse decode is token-identical to sparse decode in VRAM."""
import os

import pytest
import torch

pytestmark = pytest.mark.gpu
if not torch.cuda.is_available() or (os.name != "nt" and not hasattr(os, "O_DIRECT")):
    pytest.skip("needs CUDA and unbuffered I/O", allow_module_level=True)

from transformers import AutoTokenizer  # noqa: E402

from pocketkv.eval.ruler import make_sample  # noqa: E402
from pocketkv.index.quest import SparseConfig  # noqa: E402
from pocketkv.store.engine import OffloadedQwen2  # noqa: E402

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"


def test_offload_is_lossless_with_and_without_prefetch(tmp_path, backend):
    tok = AutoTokenizer.from_pretrained(MODEL)
    s = make_sample("niah_single", tok, 3000, seed=1)
    # tiny top-k and GPU pool so selection, misses, eviction and write-back all happen
    eng = OffloadedQwen2(MODEL, max_len=3200, sparse=SparseConfig(top_k=32), kv_path=str(tmp_path / "kv.bin"),
                         quota_tokens=1024, backend=backend)
    ids = torch.tensor([s.prompt_ids], device="cuda")
    try:
        if not torch.cuda.is_bf16_supported(including_emulation=False):
            assert eng.dtype == torch.float16 and not eng.fused
        out = {}
        for name, off, pf in (("vram", False, None), ("ondemand", True, None), ("1A", True, ("1A", 1.0)),
                              ("2M", True, ("2M", 1.5))):
            eng.offload, eng.prefetch = off, pf
            out[name] = eng.generate(ids, 40, ignore_eos=True).tolist()
            if off:
                assert eng.k_cache[0].size(2) == eng.v_cache[0].size(2) == 144
                assert eng.cache.pool.size(0) == 64 * eng.n_layers
                st = eng.cache.stats
                assert st["corrective"] > 0
                assert pf is None or st["prefetch_hits"] > 0
                assert st["prefetch_reads"] <= 39 * eng.n_layers * 8
            else:
                assert eng.cache.pool is None and eng.k_cache[0].size(2) == 3200
        assert eng.store.bytes_written > 0
        for name in ("ondemand", "1A", "2M"):
            assert out[name] == out["vram"], name
    finally:
        eng.close()


@torch.inference_mode()
def test_compact_batch_crosses_sink_and_tail_boundaries(tmp_path):
    cfg = SparseConfig(top_k=2, n_sink=1, n_local=1)
    eng = OffloadedQwen2(MODEL, batch=2, max_len=256, sparse=cfg, kv_path=str(tmp_path / "kv.bin"),
                         quota_tokens=32, prefill_chunk=32, prefetch=("1A", 1.0))
    try:
        for length in (15, 47, 97):
            ids = torch.arange(2 * length, device="cuda").view(2, length) + 100
            eng.offload = False
            eng.reset()
            ref = [eng.prefill(ids)]
            for _ in range(18):
                ref.append(eng.decode(ref[-1].argmax(-1)))
            eng.offload = True
            eng.reset()
            out = eng.prefill(ids)
            assert torch.isfinite(out).all() and torch.equal(ref[0], out)
            for expected in ref[1:]:
                out = eng.decode(out.argmax(-1))
                assert torch.isfinite(out).all() and torch.equal(out, expected)
            assert eng.k_cache[0].shape[2] == 48
            assert eng.cache.P == 2 * eng.n_layers * eng.batch
    finally:
        eng.close()

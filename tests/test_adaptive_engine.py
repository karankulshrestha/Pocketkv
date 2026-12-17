"""CPU check: adaptive budgets choose the same blocks and logits from SSD as from memory."""
import os

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from pocketkv.index.quest import SparseConfig
from pocketkv.store.engine import OffloadedQwen2

if os.name != "nt" and not hasattr(os, "O_DIRECT"):
    pytest.skip("needs unbuffered I/O", allow_module_level=True)


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory):
    path = tmp_path_factory.mktemp("tiny-qwen2")
    torch.manual_seed(0)
    # Two KV heads of 32 dims make a 16-token BF16 record exactly 4 KiB.
    model = Qwen2ForCausalLM(Qwen2Config(
        vocab_size=128, hidden_size=128, intermediate_size=128, num_hidden_layers=3,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=1024))
    with torch.no_grad():
        for layer in model.model.layers:  # random weights score blocks almost evenly
            layer.self_attn.q_proj.weight.mul_(100)
    model.save_pretrained(path)
    return str(path)


@torch.inference_mode()
@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("prefetch", [None, ("1A", 1.0)])
def test_adaptive_ssd_decode_matches_memory(tiny_model, tmp_path, monkeypatch, backend, batch, prefetch):
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *args: None)
    cfg = SparseConfig(top_k=16, min_blocks=4, n_sink=1, n_local=1, coverage=0.75)
    engine = OffloadedQwen2(tiny_model, device="cpu", batch=batch, max_len=640, sparse=cfg,
                            kv_path=str(tmp_path / "kv.bin"), quota_tokens=256, backend=backend)
    ids = torch.randint(128, (batch, 600), generator=torch.Generator().manual_seed(1))
    try:
        runs = {}
        for offload in (False, True):
            engine.offload, engine.prefetch = offload, prefetch if offload else None
            engine.reset()
            logits = [engine.prefill(ids)]
            for _ in range(24):  # crosses a block boundary, so the tail is also written back
                logits.append(engine.decode(logits[-1].argmax(-1)))
            runs[offload] = torch.stack(logits), engine.block_stats()
        assert torch.equal(runs[True][0], runs[False][0])
        assert runs[True][1] == runs[False][1]
        counts = runs[True][1]["block_counts"]
        assert len(counts) > 1 and set(counts) <= {4, 8, 16}
        assert sum(counts.values()) == 24 * engine.n_layers
        stats = engine.cache.stats
        assert stats["corrective"] > 0
        assert stats["hits"] + stats["h2d_blocks"] == batch * sum(k * n for k, n in counts.items())
        assert len(engine.cache.map) <= engine.cache.P == 16 * engine.n_layers * batch
        engine.reset()
        assert engine.block_stats() == dict(mean_blocks=None, block_counts={})
    finally:
        engine.close()

"""CPU checks: a small random Qwen3 matches Hugging Face in every decode mode."""
import os

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from pocketkv.index.quest import SparseConfig
from pocketkv.model.qwen2 import MiniQwen2
from pocketkv.store.engine import OffloadedQwen2
from pocketkv.store.verified import VerifiedQwen2

OPTIONS = dict(device="cpu", dtype=torch.float32, prefill_chunk=128, max_len=800)
IDS = torch.randint(128, (1, 600), generator=torch.Generator().manual_seed(1))
needs_direct_io = pytest.mark.skipif(os.name != "nt" and not hasattr(os, "O_DIRECT"), reason="requires direct I/O")


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("tiny-qwen3"))
    torch.manual_seed(0)
    # As in Qwen3-4B, heads * head_dim (256) differs from hidden_size (160).
    model = Qwen3ForCausalLM(Qwen3Config(
        vocab_size=128, hidden_size=160, intermediate_size=128, num_hidden_layers=3, head_dim=32,
        num_attention_heads=8, num_key_value_heads=2, max_position_embeddings=2048)).float().eval()
    model.save_pretrained(path)
    return path, model


def reference(model, count):
    out = model.generate(IDS, max_new_tokens=count, do_sample=False, eos_token_id=None, pad_token_id=0)
    return out[:, IDS.shape[1]:].tolist()


@torch.inference_mode()
def test_dense_matches_hf(tiny):
    path, model = tiny
    engine = MiniQwen2(path, **OPTIONS)
    torch.testing.assert_close(engine.prefill(IDS), model(IDS).logits[:, -1], atol=1e-5, rtol=1e-5)
    assert engine.generate(IDS, 40).tolist() == reference(model, 40)


@needs_direct_io
@torch.inference_mode()
def test_verified_matches_hf(tiny, tmp_path, backend):
    path, model = tiny
    engine = VerifiedQwen2(path, kv_path=str(tmp_path / "kv.bin"), draft_blocks=2, backend=backend, **OPTIONS)
    try:
        assert engine.generate(IDS, 40).tolist() == reference(model, 40)
        assert engine.reader.bytes_read > 0
    finally:
        engine.close()


@needs_direct_io
@torch.inference_mode()
def test_ssd_decode_matches_memory(tiny, tmp_path, monkeypatch, backend):
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *args: None)
    engine = OffloadedQwen2(tiny[0], sparse=SparseConfig(top_k=8, n_sink=1, n_local=1), quota_tokens=128,
                            kv_path=str(tmp_path / "kv.bin"), backend=backend, **OPTIONS)
    try:
        runs = []
        for engine.offload in (False, True):
            engine.reset()
            logits = [engine.prefill(IDS)]
            for _ in range(24):
                logits.append(engine.decode(logits[-1].argmax(-1)))
            runs.append(torch.stack(logits))
        assert torch.equal(*runs)
        assert engine.cache.stats["corrective"] > 0
    finally:
        engine.close()


@torch.inference_mode()
def test_4bit_matches_hf(tiny):
    pytest.importorskip("bitsandbytes")
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    path, full = tiny
    engine = MiniQwen2(path, load_in_4bit=True, **OPTIONS)
    assert type(engine.layers[0].self_attn.q_proj).__name__ == "Linear4bit"
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32, device_map={"": "cpu"}, quantization_config=BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float32))
    logits = engine.prefill(IDS)
    torch.testing.assert_close(logits, model(IDS).logits[:, -1], atol=1e-4, rtol=1e-4)
    assert not torch.allclose(logits, full(IDS).logits[:, -1], atol=1e-4)  # quantization took effect

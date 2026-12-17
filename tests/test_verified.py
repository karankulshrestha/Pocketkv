"""CPU checks: verified decoding returns the full-attention tokens whatever the draft does."""
import os

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from pocketkv import PocketKV
from pocketkv.model.qwen2 import MiniQwen2
from pocketkv.store.verified import VerifiedQwen2

if os.name != "nt" and not hasattr(os, "O_DIRECT"):
    pytest.skip("needs unbuffered I/O", allow_module_level=True)

VOCAB = 128
# FP32 keeps near-ties from resolving differently when several tokens are scored together.
OPTIONS = dict(device="cpu", dtype=torch.float32, prefill_chunk=128)


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory):
    path = tmp_path_factory.mktemp("tiny-qwen2")
    torch.manual_seed(0)
    model = Qwen2ForCausalLM(Qwen2Config(
        vocab_size=VOCAB, hidden_size=128, intermediate_size=128, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=2048))
    with torch.no_grad():
        for layer in model.model.layers:
            layer.self_attn.q_proj.weight.mul_(30)
    model.save_pretrained(path)
    return str(path)


@pytest.fixture(scope="module")
def dense(tiny_model):
    return MiniQwen2(tiny_model, max_len=1200, **OPTIONS)


@pytest.fixture
def engine(tiny_model, tmp_path, backend):
    eng = VerifiedQwen2(tiny_model, max_len=1200, kv_path=str(tmp_path / "kv.bin"), draft_blocks=2,
                        backend=backend, **OPTIONS)
    yield eng
    eng.close()


def prompt(length, seed=1):
    return torch.randint(VOCAB, (1, length), generator=torch.Generator().manual_seed(seed))


@pytest.mark.parametrize("length", [1, 15, 64, 127, 130, 600, 1001])
def test_matches_full_attention(engine, dense, length):
    ids = prompt(length)
    assert engine.generate(ids, 90).tolist() == dense.generate(ids, 90).tolist()
    st = engine.stats
    assert 89 == st["accepted"] + st["checks"] and st["accepted"] <= st["drafted"]
    if length >= 600:  # a block written by the last check is never read back
        assert engine.reader.bytes_read > 0
    assert not engine.reader.jobs


@pytest.mark.parametrize("wrong_at", [0, 1, 7, None])
def test_bad_drafts_never_reach_the_output(engine, dense, monkeypatch, wrong_at):
    ids = prompt(500)
    expected = dense.generate(ids, 70).tolist()
    draft = VerifiedQwen2.draft

    def corrupt(self, token, count, stops=()):
        out = draft(self, token, count, stops)
        done = self.length - 500 + 1  # generated tokens so far, including `token`
        truth = expected[0][done:done + count]
        return [(t + 1) % VOCAB if i == wrong_at else t for i, t in enumerate(truth)] or out

    monkeypatch.setattr(VerifiedQwen2, "draft", corrupt)
    assert engine.generate(ids, 70).tolist() == expected
    st = engine.stats
    if wrong_at is None:
        assert st["accepted"] == st["drafted"]
    else:
        assert st["accepted"] <= wrong_at * st["checks"]


def test_history_on_disk_matches_dense_kv(engine, dense):
    ids = prompt(700)
    engine.generate(ids, 80)
    dense.generate(ids, 80)
    lo, hi = engine.n_sink, engine.off_hi
    assert hi > 700 // 16 - engine.n_local  # generated blocks were written back too
    for li in range(engine.n_layers):
        rec = engine.reader.load(li, lo, hi)
        for i, cache in enumerate((dense.k_cache, dense.v_cache)):
            kv = rec[:, i].transpose(0, 1).flatten(1, 2)
            torch.testing.assert_close(kv, cache[li][0, :, lo * 16:hi * 16], atol=1e-4, rtol=1e-4)


def test_stops_at_eos_and_resets_between_requests(engine, dense):
    first, second = prompt(400, 2), prompt(300, 3)
    full = dense.generate(first, 40)[0].tolist()
    eos = full[20]
    expected = full[:full.index(eos) + 1]
    assert engine.generate(first, 40, [eos])[0].tolist() == expected
    assert engine.generate(second, 30).tolist() == dense.generate(second, 30).tolist()
    assert engine.generate(first, 40).tolist() == [full]
    assert engine.generate(first, 1).tolist() == [full[:1]]
    with pytest.raises(ValueError, match="context"):
        engine.generate(first, 900)


def test_failed_read_raises_and_the_next_request_recovers(engine, dense):
    ids = prompt(600)
    size = engine.store.L * engine.store.NB * engine.store.rec
    verify = engine.verify

    def truncated(tokens):
        engine.reader.drain()
        engine.store.resize(engine.store.rec)
        return verify(tokens)

    engine.verify = truncated
    with pytest.raises((OSError, RuntimeError)):
        engine.generate(ids, 20)
    engine.verify = verify
    engine.store.resize(size)
    assert engine.generate(ids, 20).tolist() == dense.generate(ids, 20).tolist()


def test_verify_excludes_sparse_options():
    for options in (dict(adaptive_blocks=True), dict(top_k=128), dict(prefetch=True)):
        with pytest.raises(ValueError, match="verify"):
            PocketKV(verify=True, **options)

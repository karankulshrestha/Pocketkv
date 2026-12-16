"""GPU checks: our decode loop vs Hugging Face, and sparse-attention invariants."""
import pytest
import torch

pytestmark = pytest.mark.gpu
if not torch.cuda.is_available():
    pytest.skip("needs CUDA", allow_module_level=True)

from transformers import AutoTokenizer  # noqa: E402

from pocketkv.index.quest import SparseConfig  # noqa: E402
from pocketkv.model.qwen2 import MiniQwen2  # noqa: E402
from pocketkv.trace.record import TraceRecorder  # noqa: E402

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
PROMPTS = ["Explain why the sky is blue in two sentences.",
           "Write a Python function that returns the n-th Fibonacci number.",
           "List three prime numbers greater than 100."]


@pytest.fixture(scope="module")
def tok():
    return AutoTokenizer.from_pretrained(MODEL)


@pytest.fixture(scope="module")
def engine():
    # prefill_chunk=64 so the chunked-prefill path (bottom-right causal mask) is exercised
    return MiniQwen2(MODEL, max_len=4096, sparse=SparseConfig(top_k=16, n_sink=1, n_local=1),
                     use_sparse_attention=False, prefill_chunk=64)


def _ids(tok, text):
    s = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)
    return torch.tensor([tok.encode(s)], device="cuda")


@torch.inference_mode()
def test_prefill_logits_match_hf(engine, tok):
    for p in PROMPTS:
        ids = _ids(tok, p)
        engine.reset()
        ours = engine.prefill(ids).float()
        ref = engine.hf(ids).logits[:, -1].float()
        cos = torch.nn.functional.cosine_similarity(ours, ref).item()
        assert cos > 0.999, cos
        assert ours.argmax(-1).item() == ref.argmax(-1).item()


@torch.inference_mode()
def test_greedy_matches_hf_generate(engine, tok):
    agree = 0
    for p in PROMPTS:
        ids = _ids(tok, p)
        ours = engine.generate(ids, 24)[0].tolist()
        ref = engine.hf.generate(ids, max_new_tokens=24, do_sample=False, top_k=None, top_p=None,
                                 temperature=None, pad_token_id=tok.eos_token_id)[0, ids.shape[1]:].tolist()
        n = min(len(ours), len(ref))
        agree += ours[:n] == ref[:n]
    assert agree >= 2  # bf16 kernels differ slightly from HF's; allow one late divergence


@torch.inference_mode()
def test_sparse_with_all_blocks_equals_dense(tok):
    eng = MiniQwen2(MODEL, max_len=4096, sparse=SparseConfig(top_k=10_000, n_sink=1, n_local=1))
    text = " ".join(PROMPTS * 30)
    ids = _ids(tok, text)
    sparse_out = eng.generate(ids, 16)
    eng.use_sparse_attention = False
    dense_out = eng.generate(ids, 16)
    assert sparse_out.tolist() == dense_out.tolist()
    del eng
    torch.cuda.empty_cache()


@torch.inference_mode()
def test_recording_does_not_change_output(engine, tok):
    ids = _ids(tok, " ".join(PROMPTS * 40))  # long enough that candidates exceed top_k
    plain = engine.generate(ids, 12)
    rec = TraceRecorder(k_pred=32)
    recorded = engine.generate(ids, 12, recorder=rec)
    assert plain.tolist() == recorded.tolist()
    assert len(rec.own) == 11 and rec.own[0].shape == (engine.n_layers, 1, 16)
    assert rec.pred[0].shape == (engine.n_layers, 8, 1, 32)
    assert (rec.own[-1] >= 0).all()  # every layer filled its top-k

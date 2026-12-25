"""Single-user text generation with a temporary SSD cache."""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from transformers import AutoTokenizer

from pocketkv import DEFAULT_MODEL
from pocketkv.index.quest import SparseConfig
from pocketkv.runtime import require_gpu
from pocketkv.store.engine import OffloadedQwen2
from pocketkv.store.native import DEFAULT_BACKEND, NATIVE_BACKEND
from pocketkv.store.verified import VerifiedQwen2


class PocketKV:
    """Own one model and reuse its allocations for independent greedy requests."""

    @classmethod
    def from_pretrained(cls, model_id=DEFAULT_MODEL, **kwargs):
        return cls(model_id, **kwargs)

    def __init__(self, model_id=DEFAULT_MODEL, *, max_context=8192, cache_tokens=None,
                 cache_dir=None, backend="auto", prefetch=False, adaptive_blocks=False,
                 top_k=None, coverage=None, verify=False, load_in_4bit=False):
        backend = DEFAULT_BACKEND if backend == "auto" else backend
        if backend not in (DEFAULT_BACKEND, NATIVE_BACKEND):
            raise ValueError(f"Unsupported backend for this OS. Try {DEFAULT_BACKEND}.")
        if cache_tokens is None:
            cache_tokens = 8192 if adaptive_blocks or verify else 2048
        sparse = SparseConfig.for_model(model_id, cache_tokens, adaptive_blocks=adaptive_blocks,
                                        top_k=top_k, coverage=coverage)
        if verify and (adaptive_blocks or prefetch or top_k is not None):
            raise ValueError("verify chooses its own blocks, so it excludes adaptive_blocks, top_k and prefetch")
        if max_context < 16:
            raise ValueError("max_context must be at least 16")
        require_gpu()
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        root = Path(cache_dir).expanduser() if cache_dir else Path.home()
        with ExitStack() as stack:
            tmp = stack.enter_context(TemporaryDirectory(prefix="pocketkv-", dir=root))
            shared = dict(max_len=max_context, kv_path=str(Path(tmp) / "kv.bin"), backend=backend,
                          load_in_4bit=load_in_4bit)
            if verify:
                self.engine = VerifiedQwen2(model_id, draft_blocks=cache_tokens // 16, **shared)
            else:
                self.engine = OffloadedQwen2(
                    model_id, sparse=sparse, quota_tokens=cache_tokens,
                    prefetch="auto" if prefetch else None, prefetch_limit=8 if prefetch else 0, **shared)
            stack.callback(self.engine.close)
            self._resources = stack.pop_all()

    def generate(self, prompt: str, max_new_tokens: int = 64) -> str:
        """Return only the assistant's response. Each call starts a new request."""
        return self.generate_messages([{"role": "user", "content": prompt}], max_new_tokens)

    def generate_messages(self, messages, max_new_tokens: int = 64) -> str:
        if self.engine is None:
            raise RuntimeError("PocketKV is closed")
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                  enable_thinking=False)  # ignored by templates without it
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        stop = self.engine.hf.generation_config.eos_token_id
        eos = list(stop) if isinstance(stop, (tuple, list)) else [stop]
        eos.append(self.tokenizer.eos_token_id)
        tokens = self.engine.generate(torch.tensor([ids], device=self.engine.device), max_new_tokens, eos)
        return self.tokenizer.decode(tokens[0].tolist(), skip_special_tokens=True).strip()

    def close(self):
        try:
            self._resources.close()
        finally:
            self.engine = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

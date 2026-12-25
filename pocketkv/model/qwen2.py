"""Our own Qwen2 and Qwen3 decode loop over Hugging Face weights.

We reuse the HF modules (projections, norms, MLP, rotary table) but run the layer
loop, KV cache, block index and attention ourselves, so each layer exposes:
  * "A" tap: residual entering the layer (pre-attention),
  * "M" tap: residual after attention, before the MLP (MFlashKV's "pre-MoE" point).
A lookahead prediction for target layer l from tap "dX" re-normalizes layer l-d's
X state with layer l's input RMSNorm and applies layer l's q_proj + RoPE, i.e.
MFlashKV Eq. 3 without training (Janus-style).
"""
from __future__ import annotations

from collections import Counter

import torch
from transformers import AutoModelForCausalLM

from pocketkv import TAPS
from pocketkv.index.quest import BlockIndex, SparseConfig, block_scores, rank_blocks, select_blocks, token_indices
from pocketkv.runtime import inference_dtype
from pocketkv.sparse.attention import dense_attention, sparse_decode_attention


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def _rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: [B, H, T, D]; cos, sin: [B, T, D]."""
    return x * cos[:, None] + _rotate_half(x) * sin[:, None]


def check_request(engine, input_ids: torch.Tensor, max_new_tokens: int) -> None:
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be positive")
    if input_ids.ndim != 2 or not input_ids.shape[1] or input_ids.shape[0] != engine.batch:
        raise ValueError("expected a nonempty [batch, tokens] tensor")
    if input_ids.shape[1] + max_new_tokens - 1 > min(engine.max_len, engine.hf.config.max_position_embeddings):
        raise ValueError("prompt and generation exceed the context limit")


class MiniQwen2:
    def __init__(self, model_id: str = "Qwen/Qwen2.5-1.5B-Instruct", max_len: int = 33792,
                 batch: int = 1, sparse: SparseConfig | None = None, use_sparse_attention: bool = True,
                 dtype: torch.dtype | None = None, device: str = "cuda", prefill_chunk: int = 2048,
                 load_in_4bit: bool = False):
        if batch < 1 or max_len < 2 or prefill_chunk < 1:
            raise ValueError("check batch, max_len and prefill_chunk")
        from transformers import AutoConfig
        config = AutoConfig.from_pretrained(model_id)
        if config.model_type not in ("qwen2", "qwen3") or getattr(config, "use_sliding_window", False):
            raise ValueError("PocketKV requires a full-attention Qwen2 or Qwen3 checkpoint. Try Qwen/Qwen2.5-1.5B-Instruct.")
        if dtype is None:
            dtype = inference_dtype(device)
        options = dict(config=config, dtype=dtype, attn_implementation="sdpa")
        if load_in_4bit:
            # Quantize while loading, so the full-size weights never have to fit on the GPU.
            from transformers import BitsAndBytesConfig
            options.update(device_map={"": device}, quantization_config=BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype))
        hf = AutoModelForCausalLM.from_pretrained(model_id, **options)
        self.hf = (hf if load_in_4bit else hf.to(device)).eval()
        cfg = hf.config
        m = hf.model
        self.embed, self.layers, self.norm = m.embed_tokens, m.layers, m.norm
        self.rotary, self.lm_head = m.rotary_emb, hf.lm_head
        self.n_layers = cfg.num_hidden_layers
        self.n_heads = cfg.num_attention_heads
        self.n_kv = cfg.num_key_value_heads
        self.head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // self.n_heads
        self.n_rep = self.n_heads // self.n_kv
        self.chunk, self.device, self.dtype = prefill_chunk, device, dtype
        self.sparse, self.use_sparse_attention = sparse, use_sparse_attention and sparse is not None
        if sparse is not None and sparse.n_local < 1:
            raise ValueError("n_local must be >= 1 so every candidate block is already summarized")
        self.allocate(batch, max_len)

    def allocate(self, batch: int, max_len: int) -> None:
        """(Re)allocate the KV cache and block index for batch x max_len tokens."""
        self.k_cache = self.v_cache = self.index = None
        torch.cuda.empty_cache()
        self.batch, self.max_len = batch, max_len
        self.block_counts = Counter()
        dev, dt = self.device, self.dtype
        self._allocate_kv()
        if self.sparse is not None:
            nb = max_len // self.sparse.block_size
            self.index = [BlockIndex(batch, self.n_kv, nb, self.head_dim, self.sparse.block_size, dev, dt)
                          for _ in range(self.n_layers)]
        self.length = 0

    def _kv_capacity(self) -> int:
        return self.max_len

    def _allocate_kv(self) -> None:
        shape = (self.batch, self.n_kv, self._kv_capacity(), self.head_dim)
        self.k_cache = self.v_cache = None
        self.k_cache = [torch.empty(shape, device=self.device, dtype=self.dtype) for _ in self.layers]
        self.v_cache = [torch.empty(shape, device=self.device, dtype=self.dtype) for _ in self.layers]

    def kv_bytes_per_token(self) -> int:
        """KV bytes per token across all layers (K and V)."""
        return 2 * self.n_layers * self.n_kv * self.head_dim * torch.finfo(self.dtype).bits // 8

    # ------------------------------------------------------------------ helpers
    def reset(self) -> None:
        self.length = 0
        self.block_counts.clear()
        for ix in self.index or ():
            ix.reset()

    def _select(self, layer, q, lo, hi):
        selected = select_blocks(q[:, :, 0], self.index[layer], lo, hi, self.sparse)
        self.block_counts[selected.size(1)] += 1
        return selected

    def block_stats(self):
        """Historical blocks per request, averaged over decode steps and layers."""
        count = self.block_counts.total()
        total = sum(width * times for width, times in self.block_counts.items())
        return dict(mean_blocks=round(total / count, 2) if count else None,
                    block_counts=dict(sorted(self.block_counts.items())))

    def _cos_sin(self, h: torch.Tensor, start: int, end: int):
        pos = torch.arange(start, end, device=self.device).expand(h.shape[0], -1)
        return self.rotary(h, pos)

    def _q(self, attn, x: torch.Tensor, cos, sin) -> torch.Tensor:
        B, T, _ = x.shape
        q = attn.q_proj(x).view(B, T, self.n_heads, self.head_dim)
        if hasattr(attn, "q_norm"):  # Qwen3 normalizes queries and keys per head
            q = attn.q_norm(q)
        return _rope(q.transpose(1, 2), cos, sin)

    def _qkv(self, attn, x: torch.Tensor, cos, sin):
        B, T, _ = x.shape
        k = attn.k_proj(x).view(B, T, self.n_kv, self.head_dim)
        if hasattr(attn, "k_norm"):
            k = attn.k_norm(k)
        v = attn.v_proj(x).view(B, T, self.n_kv, self.head_dim).transpose(1, 2)
        return self._q(attn, x, cos, sin), _rope(k.transpose(1, 2), cos, sin), v

    # ------------------------------------------------------------------ prefill
    def _prefill_layer(self, layer, h, kc, vc, start, end, cos, sin):
        """Run one dense chunk against either full or single-layer KV storage."""
        attn = layer.self_attn
        q, k, v = self._qkv(attn, layer.input_layernorm(h), cos, sin)
        kc[:, :, start:end] = k
        vc[:, :, start:end] = v
        o = dense_attention(q, kc[:, :, :end], vc[:, :, :end], self.n_rep)
        h = h + attn.o_proj(o.transpose(1, 2).reshape(h.shape[0], end - start, -1))
        return h + layer.mlp(layer.post_attention_layernorm(h))

    @torch.inference_mode()
    def prefill(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Dense chunked prefill. input_ids: [B, T]. Returns last-position logits [B, V]."""
        B, T = input_ids.shape
        if self.length != 0 or B != self.batch or T >= self.max_len:
            raise ValueError(f"prefill needs a reset engine, batch {self.batch}, T < {self.max_len}")
        for s in range(0, T, self.chunk):
            e = min(T, s + self.chunk)
            h = self.embed(input_ids[:, s:e])
            cos, sin = self._cos_sin(h, s, e)
            for li, layer in enumerate(self.layers):
                h = self._prefill_layer(layer, h, self.k_cache[li], self.v_cache[li], s, e, cos, sin)
        self.length = T
        for li, ix in enumerate(self.index or ()):
            ix.update(self.k_cache[li], T)
        return self.lm_head(self.norm(h[:, -1]))

    # ------------------------------------------------------------------ decode
    @torch.inference_mode()
    def decode(self, tokens: torch.Tensor, recorder=None, timer=None) -> torch.Tensor:
        """One decode step for tokens [B]. Returns logits [B, V].

        With a recorder, also scores every lookahead tap for every layer and hands
        the ranked block ids to recorder.add_step(); outputs are unaffected.
        With a timer, calls timer.mark(name) at: step start, and per layer at
        "A" (layer input), "S" (selection done), "M" (pre-MLP), "E" (layer end).
        """
        B, pos = tokens.shape[0], self.length
        n = pos + 1
        if n > self.max_len:
            raise RuntimeError("KV cache full")
        mark = timer.mark if timer is not None else (lambda _name: None)
        mark("start")
        h = self.embed(tokens[:, None])
        cos, sin = self._cos_sin(h, pos, n)
        select = self.index is not None and (self.use_sparse_attention or recorder is not None)
        if select:
            lo, hi = self.sparse.candidate_range(n)
        if recorder is not None:
            k, kp = self.sparse.top_k, recorder.k_pred
            own = torch.full((self.n_layers, B, k), -1, dtype=torch.int32, device=self.device)
            pred = torch.full((self.n_layers, len(TAPS), B, kp), -1, dtype=torch.int32, device=self.device)
            taps: list[tuple[torch.Tensor, torch.Tensor]] = []

        for li, layer in enumerate(self.layers):
            attn = layer.self_attn
            mark("A")
            h_attn_in = h
            q, k_new, v_new = self._qkv(attn, layer.input_layernorm(h), cos, sin)
            self.k_cache[li][:, :, pos:n] = k_new
            self.v_cache[li][:, :, pos:n] = v_new
            if self.index is not None:
                self.index[li].update(self.k_cache[li], n)
            if select:
                sel = self._select(li, q, lo, hi)
            if recorder is not None:
                own[li, :, :sel.shape[1]] = sel
                for j, tap in enumerate(TAPS):
                    d = int(tap[0])
                    if li - d < 0:
                        continue
                    state = taps[li - d][0 if tap[1] == "A" else 1]
                    qp = self._q(attn, layer.input_layernorm(state), cos, sin)
                    r = rank_blocks(block_scores(qp[:, :, 0], self.index[li], hi), lo, hi, kp)
                    pred[li, j, :, :r.shape[1]] = r
            mark("S")
            if self.use_sparse_attention:
                o = sparse_decode_attention(q, self.k_cache[li], self.v_cache[li],
                                            token_indices(sel, n, self.sparse), self.n_rep)
            else:
                o = dense_attention(q, self.k_cache[li][:, :, :n], self.v_cache[li][:, :, :n], self.n_rep)
            h = h + attn.o_proj(o.transpose(1, 2).reshape(B, 1, -1))
            h_mlp_in = h
            mark("M")
            h = h + layer.mlp(layer.post_attention_layernorm(h))
            mark("E")
            if recorder is not None:
                taps.append((h_attn_in, h_mlp_in))

        self.length = n
        if recorder is not None:
            recorder.add_step(pos, hi - lo, own, pred)
        logits = self.lm_head(self.norm(h[:, 0]))
        mark("end")
        return logits

    # ------------------------------------------------------------------ generate
    @torch.inference_mode()
    def generate(self, input_ids: torch.Tensor, max_new_tokens: int, eos_ids=(), recorder=None,
                 ignore_eos: bool = False) -> torch.Tensor:
        """Greedy generation from a fresh cache. Returns new tokens [B, <=max_new_tokens]."""
        check_request(self, input_ids, max_new_tokens)
        self.reset()
        tok = self.prefill(input_ids).argmax(-1)
        out = [tok]
        eos = [i for i in eos_ids if i is not None]
        stops = torch.tensor(eos, device=tok.device, dtype=tok.dtype) if eos and not ignore_eos else None
        finished = torch.zeros_like(tok, dtype=torch.bool)
        for _ in range(max_new_tokens - 1):
            if stops is not None:
                finished |= (tok[:, None] == stops).any(dim=1)
                if finished.all():
                    break
            nxt = self.decode(tok, recorder).argmax(-1)
            tok = torch.where(finished, tok, nxt) if stops is not None else nxt
            out.append(tok)
        return torch.stack(out, dim=1)
